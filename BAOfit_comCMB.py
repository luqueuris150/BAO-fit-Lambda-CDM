# BAOfit_versao2.py
# Por Lucas Pereira de Souza
# Programinha para ajuste dos dados de oscilações acústicas bariônicas e da posição do primeiro pico da CMB
# Com o modelo Lambda CDM e cálculo da densidade de matéria

# Vamos começar importando módulos importantes
import numpy as np
import scipy.integrate as integrate
import scipy.optimize as opt
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme()

# Vamos definir as funções que vamos utilizar
def E(z,Omo):
    Oro = 8.4e-5
    return 1.0/np.sqrt(1 - Omo - Oro + Omo*(1 + z)**3 + Oro*(1+z)**4)

def dE(z,Omo):
    Oro = 8.4e-5
    return (1 - (1+z)**3)/(2*(1 - Omo - Oro + Omo*(1 + z)**3 + Oro*(1+z)**4)**(3/2))

def dc(z, Omo):
    return 3e5*integrate.quad(E,0, z, args=(Omo))[0]
dc = np.vectorize(dc)

def ddc(z, Omo):
    return 3e5*integrate.quad(dE,0, z, args=(Omo))[0]
ddc = np.vectorize(ddc)

def cs(z):
    Obo = 0.05
    Ogo = 5e-5
    return 3e5/np.sqrt(3 + (9.0/4.0)*(Obo/(Ogo*z)))

def integrand(z,Omo):
    return cs(z)*E(z,Omo)

def dintegrand(z,Omo):
    return cs(z)*dE(z,Omo)

def dac(z, Omo):
    return integrate.quad(integrand,z, np.inf, args=(Omo))[0]
dac = np.vectorize(dac)

def ddac(z, Omo):
    return integrate.quad(dintegrand,z, np.inf, args=(Omo))[0]
ddac = np.vectorize(ddac)

# Esses dois são am esma função, mas um para o cálculo "normal" e o outro para fitagem
def thetabao(z,Omo):
    return 180.0*dac(z[1],Omo)/(np.pi*dc(z[0],Omo))

# Uma lida com vetores 1x2, a outra com matrizes nx2
def thetabao2(z,Omo):
    z1 = [row[1] for row in z]
    z2 = [row[0] for row in z]
    return 180.0*dac(z1,Omo)/(np.pi*dc(z2,Omo))

# Define Omo para a parte 1 e o redshift do primeiro pico da cmb
Omo = 0.3
zbao = 1060.0
zcmb = 1090.0
l_cmb = 302.0
el = 0.2
thetacmb = 180.0/l_cmb
ethetacmb = (180.0/(l_cmb*l_cmb))*el

dados = open('theta_bao.dat', 'r') # Abre o arquivo
lines = dados.readlines() # Lê as linhas
dados.close() # Fecha 
data = [item.split("\n") for item in lines] # Separa do final da linha
data = [row[0] for row in data] # Pega só a primeira coluna, pois a segunda e só uma string de espaço vazio
data = [item.split(" ") for item in data] # Separa os elementos da coluna nos espaços vazios
data = np.asarray(data, dtype=np.float64, order='C') # Transforma em matriz de pontos flutuantes
data = np.append(data, [[zcmb, thetacmb, ethetacmb]], axis=0)
zdrag1 = np.array([])
x = 0
while x < len(data):
    if data[x][0] == 1090.0:
        zdrag1 = np.append(zdrag1,1090.0)
    else:
        zdrag1 = np.append(zdrag1,1060.0)
    x = x+1

z = [row[0] for row in data] # Pega a primeira coluna pro redshift
z2 = np.linspace(0.2, 2.3, 250) # Gera 15000 pontos igualmente espaçados entre 0.2 e 2.23 p/ z teórico
z2 = np.append(z2, np.linspace(2.4, 1090, 2172))

zdrag2 = np.array([])
x = 0
while x < len(z2):
    if z2[x] == 1090.0:
        zdrag2 = np.append(zdrag2,1090.0)
    else:
        zdrag2 = np.append(zdrag2,1060.0)
    x = x+1

zz2 = np.array([z2, zdrag2])
zz2 = zz2.transpose()

thetaexp = [row[1] for row in data] # pega segunda coluna dos dados pra ser o theta_bao experimental
thetateo = [thetabao(zz2[item],Omo) for item in range(len(z2))] # calcula theta_bao teorico

erroexp = [row[2] for row in data] # Pega a terceira coluna dos dados como erro experimental

infbond = [item - 0.001 for item in zdrag1]

zz = np.array([z, zdrag1])
zz = zz.transpose()

# Para calcular o Omo como parametro livre através de best-fit
Omop, sO = opt.curve_fit(thetabao2, xdata=zz, ydata=thetaexp, sigma=erroexp, absolute_sigma=True)
# com variância sO

y = [thetabao(zz2[item], Omop) for item in range(len(z2))] # para o theta após o best-fit
ey = []
for item in range(len(z2)):
    if z2[item] == 1090:
        ey.append(np.abs((180.0/(np.pi*dc(z2[item],Omop)))*(ddac(z2[item],Omop) - (dac(z2[item],Omop)*ddc(z2[item],Omop))/dc(z2[item],Omop)))*np.sqrt(sO))
    else:
        ey.append(np.abs((180.0/(np.pi*dc(z2[item],Omop)))*(ddac(zbao,Omop) - (dac(zbao,Omop)*ddc(z2[item],Omop))/dc(z2[item],Omop)))*np.sqrt(sO))

# Estas curvas abaixo servirão apenas por questão estética, para demonstrar no grafico o erro do y
y1 = []
y2 = []
e = [item.tolist() for item in ey]
for i in range(len(y)):
    yy = y[i].tolist()
    ee = e[i]
    y1.append(yy[0] + ee[0][0])
    y2.append(yy[0] - ee[0][0])

print("O melhor ajuste para Omo será Omo = %.8f $\pm$ %.8f"%(Omop,np.sqrt(sO))) # mostra o que calculamos com um textinho, pra

# Plota a primeira figura e salva um arquivo desta
plt.figure(figsize=(12,8))
plt.errorbar(z, thetaexp, yerr=erroexp, c='r', label='Dados Experimentais', fmt='o')
plt.plot(z2,thetateo,c='b',label='Curva Teórica')
plt.legend(loc='upper left')
plt.xlabel("Redshift (z)")
plt.ylabel(r'$\theta$ (em graus)')
plt.title(r'Redshift vs $\theta$ - Dados BAO e CMB vs Curva Teórica')
plt.savefig('Parte1cmb.png')

# Plota a segunda figura e salva um arquivo desta
plt.figure(figsize=(12,8))
plt.errorbar(z, thetaexp, yerr=erroexp, c='r', label='Dados Experimentais', fmt='o')
plt.plot(z2,y,c='b',label=(r'Best-Fit $\Omega_{mo}$ = %.8f $\pm$ %.8f'%(Omop,np.sqrt(sO))))
plt.fill_between(z2,y1,y2) # Para o erro propagado
plt.legend(loc='upper left')
plt.xlabel("Redshift (z)")
plt.ylabel(r'$\theta$ (em graus)')
plt.title(r'Redshift vs $\theta_{BAO}$ - BAO e CMB vs Curva Teórica')
plt.savefig('Parte2cmb.png')

plt.show()
# Fim
