x = [1,2]
We = [0.6,0.8]
Wd = [0.9,0.3]
n=0.1
epoch = 20

def encode(We,x):
    return sum([We[i] * x[i] for i in range(len(We))])

def decode(Wd, z):
    return [round((Wd[i]*z), 2) for i in range(len(Wd))]

def reconstruct(xn, x):
    return [round(xn[i]-x[i], 2) for i in range(len(xn))]

def lossFunction(e):
    return round(sum([round(e[i] ** 2, 3) for i in range(len(e))])/2,3)

def gradient(e,z,Wd,x):
    DWd = [round(e[i]*z,3) for i in range(len(e))]
    Dz = sum([round(Wd[i]*e[i],3) for i in range(len(Wd))])
    DWe = [round(x[i]*Dz,3) for i in range(len(x))]

    return DWe,DWd

def weightUpdate(We,Wd,DWe,DWd,n):
    nWe = [round(We[i]-n*DWe[i],3) for i in range(len(We))]
    nWd = [round(Wd[i]-n*DWd[i],3) for i in range(len(Wd))]

    return nWe,nWd

print("Epoch\tWe\t\tWd\t\tx\tz\txn\t\te\t\tL\tDWe\t\t\tDWd\t\tnWe\t\tnWd")

i = 0
while True:
    z = encode(We, x)
    xn = decode(Wd, z)
    e = reconstruct(xn, x)
    L = lossFunction(e)
    DWe,DWd = gradient(e,z,Wd,x)
    nWe,nWd = weightUpdate(We,Wd,DWe,DWd,n)

    print(f"{i}\t{We}\t{Wd}\t{x}\t{z}\t{xn}\t{e}\t{L}\t{DWe}\t{DWd}\t{nWe}\t{nWd}")

    if We == nWe and Wd == nWd:
        print(f"Tuned at epoch {i}.")        
        break

    We,Wd = nWe,nWd
    i+=1