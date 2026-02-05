import numpy as np, finufft
N=10; K=5
x = np.random.rand(N)*2*np.pi-np.pi
y = np.random.rand(N)*2*np.pi-np.pi
z = np.random.rand(N)*np.pi
c = np.random.rand(N)+1j*np.random.rand(N)
nx = np.arange(K, dtype=np.float64)
ny = np.zeros(K, dtype=np.float64)
nz = np.ones(K, dtype=np.float64)
print("before")
out = finufft.nufft3d3(
    x,y,z,c,nx,ny,nz,
    isign=+1,eps=1e-9)
print("after", out.shape)
