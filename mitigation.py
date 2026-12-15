"""Visibility-domain estimators. Only contaminated data enter the algorithms."""
import numpy as np
from scipy.fft import ifft2

UPPER = np.triu_indices(69, 1)


def hermitian(vector):
    matrix = np.zeros((69, 69), complex)
    matrix[UPPER] = vector
    return matrix + matrix.conj().T


def separate(matrix, reweighted=False, penalty=None):
    """Complex ADMM. RPCA retains the low-rank term. RNN removes low-rank RFI."""
    weight = penalty if penalty is not None else (0.055 if reweighted else 1/np.sqrt(69))
    norm = np.linalg.norm(matrix)
    if not norm:
        return matrix.copy()
    sparse = np.zeros_like(matrix)
    dual = np.zeros_like(matrix)
    mu = 1.25 / np.max(np.abs(np.linalg.eigvalsh(matrix)))
    threshold = np.ones(69)
    for iteration in range(45):
        # Hermitian spectral shrinkage equals SVT when signed eigenvalues are retained.
        values, basis = np.linalg.eigh(matrix - sparse + dual / mu)
        shrunk = np.maximum(np.abs(values) - threshold / mu, 0)
        if reweighted:
            # Positive semidefinite RFI model, with the missing autocorrelation unpenalized.
            shrunk[values < 0] = 0
            threshold = 1 / (1 + shrunk / 12)
        low = (basis * (np.sign(values)*shrunk)) @ basis.conj().T
        diff = matrix - low + dual / mu
        sparse = diff * np.maximum(1 - weight / (mu*np.maximum(abs(diff), 1e-12)), 0)
        if reweighted:
            np.fill_diagonal(sparse, np.diag(diff))
        error = matrix - low - sparse
        dual += mu * error
        mu *= 1.35
        if np.linalg.norm(error) < 1e-5*norm:
            break
    return hermitian((matrix-low if reweighted else low)[UPPER])


class Clean:
    """Long-baseline dirty image, adaptive peak search and subpixel subtraction."""
    def __init__(self, geom):
        # Recover spatial frequencies from the phase changes between adjacent pixels.
        f = geom['F']
        xi, eta = geom['xi'], geom['eta']
        k = np.flatnonzero(xi != xi[0])[0]
        v = np.angle(f[1]/f[0]) / (2*np.pi*(eta[1]-eta[0]))
        u = (np.angle(f[k]/f[0])/(2*np.pi)-v*(eta[k]-eta[0])) / (xi[k]-xi[0])
        idx = geom['uv_inverse_index'][len(UPPER[0]):]
        self.spacing = np.array([0.875/2, np.sqrt(3)*0.875/2])
        self.freq = np.rint(np.column_stack([u,v])[idx] / self.spacing).astype(int)
        self.long = np.linalg.norm(self.freq*self.spacing,axis=1) >= 9
        self.grid = np.array([256,192])
        self.indices = np.ravel_multi_index(self.freq[self.long].T, self.grid, mode='wrap')
        self.phase = 2*np.pi*self.freq[self.long]
        self.curvature = np.linalg.inv(self.phase.T @ self.phase)

    def __call__(self, matrix, prior=None, cutoff=0.035):
        # In the guided variant the diffusion estimate is used only during source fitting.
        residual = (matrix if prior is None else matrix-prior)[UPPER][self.long].copy()
        output = matrix[UPPER].copy()
        for _ in range(12):
            spectrum = np.bincount(self.indices, residual.real, minlength=self.grid.prod())
            imag = np.bincount(self.indices, residual.imag, minlength=self.grid.prod())
            dirty = ifft2((spectrum+1j*imag).reshape(self.grid)).real
            peak = np.unravel_index(dirty.argmax(), dirty.shape)
            limit = max(cutoff, 5*np.sqrt(np.mean(abs(residual)**2)/(2*len(residual))))
            if dirty[peak]*dirty.size/len(residual) < limit:
                break
            position = peak / self.grid
            # Maximize the matched-filter response in a neighborhood of the peak.
            for _ in range(6):
                aligned = residual*np.exp(1j*(self.phase @ position))
                amplitude = aligned.real.mean()
                shift = self.curvature @ (self.phase.T @ aligned.imag) / max(amplitude,1e-9)
                position -= np.clip(shift, -1/self.grid, 1/self.grid)
                if np.linalg.norm(shift) < 1e-7:
                    break
            atom = np.exp(-2j*np.pi*(self.freq @ position))
            amplitude = np.vdot(atom[self.long], residual).real/len(residual)
            if amplitude < limit:
                break
            output -= amplitude*atom
            residual -= amplitude*atom[self.long]
        return hermitian(output)


def tre_terms(direct, prediction, clean_mask, geom):
    """Eq. 25, masked RMSE plus half mean gradient per hexagonal pixel."""
    from scipy.spatial import cKDTree
    valid = geom['affov_mask']
    flags = np.asarray(clean_mask)
    if flags.shape != valid.shape or not np.isin(flags, [0,1]).all():
        raise ValueError('M must have one binary value per pixel')
    good = flags.astype(bool) & valid
    bad = valid & ~good
    if not good.any() or not bad.any():
        raise ValueError('Both regions must be present inside AF-FOV')
    coords = np.column_stack([geom['xi'],geom['eta']])
    distance, near = cKDTree(coords).query(coords[bad], k=7)
    pitch = np.median(distance[:,1])
    # At the crop boundary fewer than six first-ring neighbors are available.
    adjacent = distance[:,1:] < 1.05*pitch
    offsets = (coords[near[:,1:]]-coords[bad,None,:])/pitch
    offsets *= adjacent[:,:,None]
    diff = (prediction[near[:,1:]]-prediction[bad,None])*adjacent
    gradient = (np.linalg.pinv(offsets) @ diff[:,:,None]).squeeze(-1)
    preservation = np.sqrt(np.mean((direct[good]-prediction[good])**2))
    smoothness = 0.5*np.mean(np.linalg.norm(gradient,axis=1))
    return preservation, smoothness


def tre(direct, prediction, clean_mask, geom):
    return sum(tre_terms(direct, prediction, clean_mask, geom))
