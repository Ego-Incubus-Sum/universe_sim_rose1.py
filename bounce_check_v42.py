# Bianchi-I collapse in Einstein-Cartan (spin-torsion) gravity, units kappa=1.
# 3H^2 = eps0 a^-4 + (Sigma - A) a^-6 ; shear sigma^2 = Sigma a^-6 ; torsion kappa*alpha*n^2 = A a^-6
# Raychaudhuri: dH/dt = -H^2 - (2/3)sigma^2 - (1/6)(eps+3p-4 alpha n^2), radiation p=eps/3
import numpy as np
def run(S, eps0=1.0, A=1.0, a0=1.0):
    Sig=S*A; a=a0
    H2=(eps0*a**-4+(Sig-A)*a**-6)/3
    if H2<=0: return None
    H=-np.sqrt(H2); dt=1e-5; amin=a
    for _ in range(4_000_000):
        eps=eps0*a**-4
        dH=-H*H-(2/3)*Sig*a**-6-(1/6)*(2*eps-4*A*a**-6)
        H+=dH*dt; a+=a*H*dt
        amin=min(amin,a)
        if a<1e-3: return ("singular",amin)
        if H>0 and a>1.5*amin: return ("bounce",amin)
    return ("?",amin)
for S in [0.0,0.3,0.6,0.9,0.99,1.0,1.1,2.0]:
    r=run(S, a0=3.0)
    pred = ((1-S)/1.0)**0.5 if S<1 else None  # a_b = sqrt((A-Sig)/eps0)
    print(f"S={S:4}: {r[0]:9s} a_min={r[1]:.4f}  predicted a_b={pred}")
# post-bounce isotropization: shear fraction Omega_s = sigma^2/(3H^2)
S=0.5; ab=np.sqrt(1-S)
for x in [1.01,2,10,100,1000]:
    a=ab*x; H2=(a**-4+(S-1)*a**-6)/3
    print(f"a/a_b={x:7}: Omega_shear={S*a**-6/(3*H2):.3e}")
