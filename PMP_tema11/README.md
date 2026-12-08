# Tema 8 - Laboratorul 11 (Inferenta Bayesiana cu PyMC)

## Fisiere
- `ex1.py` + `ex1_rate_zilnice.png`, `ex1_pmean_pw.png`, `ex1_predictiv.png`
- `ex2.py` + `ex2_trafic.png`, `ex2_lambda.png`, `ex2_predictiv.png`

---

## Exercitiul 1 - Estimarea ratelor zilnice de conversie

### Model si esantionare
- Priori independenti: `p_i ~ Beta(2, 2)` pentru cele 7 zile (`shape=7`), verosimilitate `K_i | p_i ~ Binomial(n_i, p_i)`.
- Esantionare in PyMC: `4` lanturi, `1000` tune, `2000` draws/lant (`random_seed=42`). Convergenta buna (`r_hat = 1.00`, `0` divergente).

### Rezultate
| Ziua | k/n (observat) | Media PyMC | Exact Beta-Binomial | HDI 95% |
| --- | --- | --- | --- | --- |
| 1 | 0.1000 | 0.1151 | 0.1154 | [0.0569, 0.1746] |
| 2 | 0.1250 | 0.1373 | 0.1371 | [0.0815, 0.2006] |
| 3 | 0.1333 | 0.1427 | 0.1429 | [0.0893, 0.1989] |
| 4 | 0.0556 | 0.0747 | 0.0745 | [0.0262, 0.1280] |
| 5 | 0.1250 | 0.1321 | 0.1324 | [0.0877, 0.1784] |
| 6 | 0.1091 | 0.1226 | 0.1228 | [0.0670, 0.1844] |
| 7 | 0.1385 | 0.1493 | 0.1493 | [0.0920, 0.2126] |

- `p_mean`: media = `0.1248`, HDI 95% = `[0.1046, 0.1470]`
- `p_w` (rata ponderata): media = `0.1283`, HDI 95% = `[0.1072, 0.1492]`
- `P(ziua 4 are cea mai mica rata | date)` = `0.7346` (`73.46%`)
- Predictie pentru 150 de vizitatori noi (cu rata zilei 7): media = `22.44` achizitii, HDI 95% = `[10, 34]`, `P(K_nou >= 20)` = `0.6560` (`65.60%`).

### Interpretare
- Mediile a posteriori coincid aproape exact cu formula analitica din conjugarea Beta-Binomial (`(2 + k_i) / (4 + n_i)`). Fata de frecventele observate `k_i / n_i`, mediile a posteriori sunt usor mai mari deoarece priorul `Beta(2, 2)` are media `0.5` si trage usor estimarile in sus (mai ales in ziua 4, unde sunt mai putini vizitatori).
- Ziua 4 are cea mai mare sansa sa fie ziua cu cea mai mica rata de conversie (`73.46%`), dar nu e o certitudine completa din cauza suprapunerii intervalelor de incertitudine.
- Diferenta intre `p_mean` si `p_w`: `p_mean` da aceeasi greutate fiecarei zile (`1/7`), iar `p_w` pondereaza fiecare zi dupa numarul de vizitatori `n_i`. `p_w` (`0.1283`) e putin mai mare decat `p_mean` (`0.1248`) deoarece ziua 4 (cea mai slaba rata) are cel mai mic trafic (`90`), iar zilele cu rate mai bune (3, 5, 7) au trafic mai mare.
- Pentru 150 de vizitatori noi in conditiile zilei 7, probabilitatea de a obtine cel putin 20 de achizitii este de `65.60%`.

![Rate zilnice si p_mean](ex1_rate_zilnice.png)
![Comparatie p_mean vs p_w](ex1_pmean_pw.png)
![Predictie ziua 7](ex1_predictiv.png)

---

## Exercitiul 2 - Detectarea schimbarilor in intensitatea traficului

### Model, priori si esantionare
- Datele din `traffic.csv` acopera `1200` de minute (4:00 - 24:00). Modelul foloseste 5 regimuri Poisson definite cu `pm.math.switch`.
- Pentru pragurile `tau_1..tau_4` am folosit distributii `DiscreteUniform` independente, centrate in jurul minutelor `180, 240, 720, 900` cu marja `+/- 25` minute (`[155, 205]`, `[215, 265]`, `[695, 745]`, `[875, 925]`). Ferestrele disjuncte asigura ordinea lor.
- Pentru ratele `lambda_j` am ales `Exponential(1 / y.mean())`: asigura valori strict pozitive si fixeaza media a priori la media observata a traficului (`~12.69` masini/min), fiind un prior slab informativ care lasa datele sa determine valorile pe fiecare regim.
- Esantionare in PyMC: `4` lanturi, `1000` tune, `2000` draws/lant (`NUTS` pentru `lam`, `Metropolis` pentru `tau`, `random_seed=42`). Convergenta buna (`r_hat` intre `1.00` si `1.01`, `0` divergente).

### Rezultate
- **Momentele de schimbare (moduri marginale):**
  - `tau1 = 186` min -> `07:06`
  - `tau2 = 253` min -> `08:13`
  - `tau3 = 722` min -> `16:02`
  - `tau4 = 893` min -> `18:53`

- **Ratele de trafic:**
| Regim | Mod | Media | HDI 95% |
| --- | --- | --- | --- |
| `lam1` (04:00 - 07:06) | 12.20 | 12.23 | [11.72, 12.73] |
| `lam2` (07:06 - 08:13) | 17.88 | 17.95 | [16.95, 18.99] |
| `lam3` (08:13 - 16:02) | 13.01 | 12.99 | [12.65, 13.32] |
| `lam4` (16:02 - 18:53) | 14.75 | 14.75 | [14.19, 15.35] |
| `lam5` (18:53 - 24:00) | 10.19 | 10.17 | [9.83, 10.54] |

- **Probabilitatea sensului anticipat:** `P(lam2 > lam1, lam3 < lam2, lam4 > lam3, lam5 < lam4 | date) = 1.0000` (`100%`).
- **Verificare predictiva a posteriori:** `96.67%` dintre observatii cad in intervalul predictiv de 95%. Media observata (`12.69`) coincide cu cea simulata (`12.69`), iar deviatia standard observata (`4.11`) este aproape identica cu cea simulata (`4.08`).

### Interpretare
- Schimbarile de trafic apar exact in jurul orelor asteptate: varful de dimineata intre `07:06` si `08:13` (`~18` masini/min), apoi o scadere pe parcursul zilei (`~13`), o noua crestere dupa-amiaza intre `16:02` si `18:53` (`~14.8`), urmata de scaderea de seara (`~10.2`).
- Modelul nu a impus ordinea ratelor, dar datele confirma cu probabilitate `1.0000` sensul anticipat al tuturor celor patru schimbari.
- Verificarea predictiva arata ca modelul Poisson cu 5 regimuri reproduce foarte bine atat nivelul mediu, cat si variabilitatea datelor (fara semne de supradispersie fata de ipoteza Poisson).

![Date observate trafic](ex2_trafic.png)
![Evolutia lambda(t)](ex2_lambda.png)
![Verificare predictiva](ex2_predictiv.png)