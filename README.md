# Tutorial de Matrices Dispersas en Python (`scipy.sparse`)

Las **matrices dispersas** (*sparse matrices*) son matrices donde la gran mayoría de sus elementos son cero. En simulación numérica (diferencias finitas, elementos finitos, volúmenes finitos), grafos y ciencia de datos, almacenar y operar solo sobre los elementos distintos de cero permite pasar de **gigabytes** a **megabytes** de memoria RAM y acelerar drásticamente la resolución de sistemas lineales $A u = b$.

---

## 1. ¿Por qué usar matrices dispersas? (2 GiB vs ~1 MiB)

Consideremos una matriz cuadrada $A \in \mathbb{R}^{N \times N}$ en doble precisión (`float64`, 8 bytes por elemento):

- **Almacenamiento denso**: guarda los $N^2$ elementos, incluidos los ceros.
  $$\text{Memoria densa} = N^2 \times 8 \text{ bytes}$$
  Para $N = 16\,384$ (por ejemplo, una malla 2D de $128 \times 128$ nodos):
  $$16\,384^2 \times 8 = 2\,147\,483\,648 \text{ bytes} = 2048 \text{ MiB} = \mathbf{2\text{ GiB}}$$

- **Almacenamiento disperso (CSR)**: guarda únicamente los $\text{nnz}$ (*number of non-zeros*) elementos no nulos mediante tres arreglos:
  - `data` ($\text{nnz} \times 8$ bytes): valores distintos de cero.
  - `indices` ($\text{nnz} \times 4$ bytes): índice de columna de cada valor.
  - `indptr` ($(N + 1) \times 4$ bytes): desplazamiento donde empieza cada fila.

  En una discretización 2D con stencil de 5 puntos, cada fila tiene como máximo 5 elementos no nulos ($\text{nnz} \approx 5N \approx 81\,920$). El tamaño total en CSR es de apenas **~1.0 MiB** (más de **2000×** menos memoria).

- **Interpretación de la gráfica**: en escala lineal (izquierda), la curva densa crece cuadráticamente ($O(N^2)$) hasta alcanzar la línea de **2 GiB** en $N = 16\,384$, mientras que la curva CSR permanece visualmente pegada al eje horizontal ($O(N)$). En escala logarítmica (derecha), la separación vertical muestra una brecha constante de varios órdenes de magnitud entre ambos formatos.

![Comparación de memoria densa vs dispersa CSR](figures/memory_comparison.png)

### Formatos principales en `scipy.sparse`

| Formato | Descripción | Uso recomendado |
| :--- | :--- | :--- |
| **COO** (`coo_matrix`) | Lista de tripletas `(fila, columna, valor)` | Construcción / ensamblaje incremental (FEM, FVM) |
| **CSR** (`csr_matrix`) | Compresión por filas (*Compressed Sparse Row*) | Productos $A x$, slicing por filas, solvers (`spsolve`) |
| **CSC** (`csc_matrix`) | Compresión por columnas (*Compressed Sparse Column*) | Slicing por columnas, factorizaciones LU/Cholesky |
| **DIA** (`dia_matrix`) | Almacenamiento por diagonales | Matrices estrictamente bandadas (FDM en mallas regulares) |

---

## 2. Ejemplos con Ecuaciones Diferenciales Parciales (EDP)

### 2.1. Ecuación de Laplace por Diferencias Finitas (FDM)

Buscamos $u(x, y)$ en $[0,1]^2$ tal que $-\nabla^2 u = 0$, con $u(x,1) = \sin(\pi x)$ y $u = 0$ en los otros tres bordes.

1. **Deducción del stencil**: expandiendo $u(x \pm h_x, y)$ en serie de Taylor hasta orden $O(h_x^4)$ y sumando ambas expansiones, los términos impares se cancelan:
   $$\frac{\partial^2 u}{\partial x^2}(x_i, y_j) = \frac{u_{i-1,j} - 2u_{i,j} + u_{i+1,j}}{h_x^2} + O(h_x^2)$$
   Análogamente en $y$, sustituyendo en $-\nabla^2 u = 0$ resulta:
   $$\frac{-u_{i-1,j} + 2u_{i,j} - u_{i+1,j}}{h_x^2} + \frac{-u_{i,j-1} + 2u_{i,j} - u_{i,j+1}}{h_y^2} = 0$$
2. **Estructura del sistema**: con numeración lexicográfica $k = j\,n_x + i$, la matriz $A$ es simétrica definida positiva con 5 diagonales (la diagonal principal y las bandas $\pm 1$, $\pm n_x$, anulando los acoplamientos en los bordes izquierdo/derecho). Los valores conocidos en $y = 1$ pasan al vector $b$.

- **Condiciones de frontera (Dirichlet)**: $u(x,1) = \sin(\pi x)$ en el borde superior y $u = 0$ en $x=0$, $x=1$ e $y=0$.
- **Implementación**: [`src/laplace_fdm.py`](src/laplace_fdm.py)
- **Interpretación de la gráfica**: a la izquierda, `spy` muestra la estructura de 5 diagonales característica del stencil de 5 puntos. A la derecha, la solución armónica $u(x,y)$ alcanza su máximo ($1.0$) en el borde superior $y=1$ y decae suavemente hacia $0$ en el resto del dominio, sin oscilaciones.

![Solución de Laplace 2D por FDM](figures/laplace_fdm.png)

---

### 2.2. Ecuación de Poisson por Diferencias Finitas (FDM)

Resolvemos $-\nabla^2 u = f(x, y)$ en $[0,1]^2$ con $u = 0$ en toda la frontera y término fuente $f(x, y) = 2\pi^2 \sin(\pi x)\sin(\pi y)$, cuya solución analítica es $u(x,y) = \sin(\pi x)\sin(\pi y)$.

- **Deducción del sistema**: aplicando exactamente la misma discretización de segundo orden que en Laplace al operador $-\nabla^2 u$, se obtiene la misma matriz dispersa $A$ en **CSR**. La diferencia radica en el lado derecho, donde $b_k = f(x_i, y_j)$ recoge la fuente evaluada en cada nodo interior.

- **Condiciones de frontera (Dirichlet homogéneas)**: $u = 0$ en toda la frontera $\partial\Omega$.
- **Implementación**: [`src/poisson_fdm.py`](src/poisson_fdm.py)
- **Interpretación de la gráfica**: el patrón `spy` (izquierda) es idéntico al de Laplace. A la derecha, el campo solución forma una campana simétrica centrada en $(0.5, 0.5)$ con valor máximo $1.0$, y el error máximo respecto a la solución exacta es del orden de $O(h^2) \approx 10^{-4}$–$10^{-3}$.

![Solución de Poisson 2D por FDM](figures/poisson_fdm.png)

---

### 2.3. Ecuación de Calor por Elementos Finitos (FEM $P_1$)

Partimos de $\frac{\partial u}{\partial t} - \nabla^2 u = 0$ en $[0,1]^2$ con $u = 0$ en la frontera y un pulso gaussiano inicial.

1. **Formulación débil**: multiplicamos por una función test $v \in H_0^1(\Omega)$ e integramos sobre $\Omega$. Aplicando la identidad de Green (integración por partes) y usando $v|_{\partial\Omega} = 0$:
   $$\int_\Omega \frac{\partial u}{\partial t} v \, d\Omega + \int_\Omega \nabla u \cdot \nabla v \, d\Omega = 0$$
2. **Discretización espacial $P_1$**: aproximamos $u_h(x,y,t) = \sum_{j} u_j(t)\phi_j(x,y)$ y tomamos $v = \phi_i$. Sobre cada triángulo $e$ de área $|T_e|$, las funciones lineales tienen gradiente constante, lo que permite calcular exactamente las matrices locales $3\times 3$ de masa $M^e_{ab} = \int_{T_e} \phi_a \phi_b$ y rigidez $K^e_{ab} = \int_{T_e} \nabla\phi_a\cdot\nabla\phi_b$, ensambladas en **COO** → **CSR**.
3. **Discretización temporal (Euler implícito)**:
   $$M \frac{u^{n+1} - u^n}{\Delta t} + K u^{n+1} = 0 \implies (M + \Delta t K) u^{n+1} = M u^n$$

- **Condiciones de frontera e inicial**: Dirichlet $u = 0$ en $\partial\Omega$; condición inicial $u(x,y,0) = e^{-40((x-0.5)^2 + (y-0.5)^2)}$.
- **Implementación**: [`src/heat_fem.py`](src/heat_fem.py)
- **Interpretación de la gráfica**: el patrón `spy` (izquierda) muestra la conectividad de la malla triangular (banda principal más amplia que en FDM por las conexiones diagonales de los triángulos). A la derecha, el pulso gaussiano inicial se ha difundido suavemente manteniendo la simetría radial y respetando $u=0$ en los bordes.

![Solución de Ecuación de Calor 2D por FEM](figures/heat_fem.png)

![Animación de Ecuación de Calor 2D por FEM](figures/heat_fem.gif)

---

### 2.4. Ecuación de Transporte (Advección-Difusión) por Volúmenes Finitos (FVM)

Consideramos $\mathbf{v} \cdot \nabla u - D \nabla^2 u = 0$ en $[0,1]^2$ con $\mathbf{v} = (1.0, 0.5)$ y $D = 0.02$.

1. **Balance integral**: integramos sobre cada volumen de control $\Omega_{i,j}$ de tamaño $h_x \times h_y$ y aplicamos el teorema de la divergencia:
   $$\int_{\partial\Omega_{i,j}} (\mathbf{v} u - D \nabla u) \cdot \mathbf{n} \, ds = 0$$
2. **Flujos en las caras**: el flujo difusivo en cada cara se aproxima por diferencias centrales (p. ej. $-D(u_{i+1,j}-u_{i,j})/h_x$), mientras que el flujo advectivo se aproxima con **upwind** (como $v_x > 0, v_y > 0$, la cara Este toma $u_{i,j}$ y la Oeste toma $u_{i-1,j}$). Agrupando coeficientes se obtiene $a_P u_{i,j} - a_W u_{i-1,j} - a_E u_{i+1,j} - a_S u_{i,j-1} - a_N u_{i,j+1} = b_{i,j}$, donde $a_W \neq a_E$ hace que la matriz sea **no simétrica**.

- **Condiciones de frontera**: entrada en el borde izquierdo $u(0,y) = 1$ para $y < 0.5$ ($0$ para $y \ge 0.5$) y en el borde inferior $u(x,0) = 1$; salida/borde nulo $u(1,y) = 0$ y $u(x,1) = 0$.
- **Implementación**: [`src/transport_fvm.py`](src/transport_fvm.py)
- **Interpretación de la gráfica**: `spy` (izquierda) exhibe la estructura de 5 diagonales, aunque sus pesos son asimétricos. A la derecha, la concentración $u=1$ que entra por el borde inferior y la mitad inferior del borde izquierdo es transportada diagonalmente hacia arriba y a la derecha por el campo $\mathbf{v}=(1.0, 0.5)$ mientras se difunde gradualmente.

![Solución de Ecuación de Transporte 2D por FVM](figures/transport_fvm.png)

Para la versión **no estacionaria** $\frac{\partial u}{\partial t} + \mathbf{v}\cdot\nabla u - D\nabla^2 u = 0$ partiendo de $u^0 = 0$, se aplica Euler implícito $(I + \Delta t A) u^{n+1} = u^n + \Delta t b$ factorizando $I + \Delta t A$ una sola vez con `splu`:

![Animación de Ecuación de Transporte 2D no estacionaria por FVM](figures/transport_unsteady.gif)

---

### 2.5. Navier-Stokes estacionario 2D (Taylor-Hood $P_2/P_1$: Punto Fijo, Uzawa y Complemento de Schur)

Resolvemos las ecuaciones incompresibles de Navier-Stokes en $[0,1]^2$ (cavidad impulsada con $u_x(x,1) = 1$, $\nu = 0.1$):
$$-\nu \nabla^2 \mathbf{u} + (\mathbf{u} \cdot \nabla)\mathbf{u} + \nabla p = \mathbf{0}, \qquad \nabla \cdot \mathbf{u} = 0$$

1. **Formulación débil mixta ($P_2/P_1$)**: multiplicamos por $(\mathbf{v}, q) \in V_h \times Q_h$ (velocidad cuadrática $P_2$, presión lineal $P_1$ para cumplir la estabilidad *inf-sup*) e integramos por partes:
   $$\nu \int_\Omega \nabla \mathbf{u} : \nabla \mathbf{v} + \int_\Omega ((\mathbf{u}\cdot\nabla)\mathbf{u})\cdot\mathbf{v} - \int_\Omega p (\nabla\cdot\mathbf{v}) = 0, \qquad -\int_\Omega q(\nabla\cdot\mathbf{u}) = 0$$
2. **Linealización (Punto Fijo / Picard)**: congelamos la velocidad convectiva en $\mathbf{u}^k$, generando en cada iteración el sistema disperso de punto silla:
   $$\begin{pmatrix} F(\mathbf{u}^k) & B^T \\ B & 0 \end{pmatrix} \begin{pmatrix} \mathbf{u}^{k+1} \\ p^{k+1} \end{pmatrix} = \begin{pmatrix} \mathbf{f} \\ g \end{pmatrix}, \qquad F(\mathbf{u}^k) = \nu A + C(\mathbf{u}^k)$$
3. **Estrategias comparadas**:
   - **Punto Fijo directo**: resuelve el sistema bloque completo en `CSR` con `spsolve`.
   - **Uzawa**: actualiza $p^{m+1} = p^m + \alpha (B\mathbf{u}^m - g)$ resolviendo $\mathbf{u}^m = F^{-1}(\mathbf{f} - B^T p^m)$ con `splu(F)`.
   - **Complemento de Schur**: sustituyendo $\mathbf{u} = F^{-1}(\mathbf{f} - B^T p)$ en $B\mathbf{u}=g$ se obtiene $S p = B F^{-1}\mathbf{f} - g$ con $S = B F^{-1} B^T$ implementado como `LinearOperator` y resuelto con `gmres` (necesario porque $C(\mathbf{u}^k)$ es no simétrica).

- **Condiciones de frontera (cavidad impulsada)**: $u_x(x,1) = 1, u_y(x,1) = 0$ en la tapa superior; $\mathbf{u} = \mathbf{0}$ en los otros tres bordes; $p(0,0) = 0$ para fijar la constante de presión.
- **Implementación**: [`src/navier_stokes_th.py`](src/navier_stokes_th.py)
- **Interpretación de la gráfica**: `spy` (izquierda) muestra la estructura $2\times 2$ de punto silla: el bloque superior izquierdo $F$ (velocidad $P_2$), las bandas rectangulares $B$ y $B^T$ (acoplamiento $P_2$–$P_1$) y el bloque nulo inferior derecho. En el centro, las líneas de corriente muestran el vórtice primario característico de la cavidad impulsada. A la derecha, **Punto Fijo** converge en ~5 iteraciones y **Schur (GMRES)** alcanza tolerancia máquina mucho más rápido que **Uzawa** sin precondicionar.

![Solución de Navier-Stokes 2D Taylor-Hood](figures/navier_stokes_th.png)

---

### 2.6. Problema de Stokes 2D (Taylor-Hood $P_2/P_1$: Uzawa y Schur CG)

En el límite viscoso ($\text{Re} \to 0$) se desprecia la convección:
$$-\nu \nabla^2 \mathbf{u} + \nabla p = \mathbf{0}, \qquad \nabla \cdot \mathbf{u} = 0$$
La deducción débil es idéntica a la sección anterior pero con $C = 0$, por lo que $F = \nu A$ es **simétrica definida positiva (SPD)**. En consecuencia, el complemento de Schur $S = B (\nu A)^{-1} B^T$ también es SPD, lo que garantiza la convergencia de **Uzawa** y permite resolver $S p = B F^{-1}\mathbf{f} - g$ mediante **Gradiente Conjugado (`cg`)**.

- **Condiciones de frontera**: mismas condiciones de cavidad impulsada ($u_x(x,1)=1$, $\mathbf{u}=\mathbf{0}$ en el resto, $p(0,0)=0$).
- **Implementación**: [`src/stokes_th.py`](src/stokes_th.py)
- **Interpretación de la gráfica**: el patrón `spy` (izquierda) y el vórtice simétrico de la cavidad (centro) reflejan la ausencia de convección (el centro del vórtice está perfectamente alineado en $x = 0.5$). A la derecha, **Schur (CG)** converge en muy pocas iteraciones gracias a la simetría SPD, superando ampliamente a **Uzawa**.

![Solución de Stokes 2D Taylor-Hood](figures/stokes_th.png)

---

### 2.7. Navier-Stokes No Estacionario 2D (IMEX y Chorin-Temam)

Para la evolución temporal $\frac{\partial \mathbf{u}}{\partial t} - \nu \nabla^2 \mathbf{u} + (\mathbf{u} \cdot \nabla)\mathbf{u} + \nabla p = \mathbf{0}$ con $\nabla \cdot \mathbf{u} = 0$:

1. **Esquema IMEX (acoplado, $P_2/P_1$)**: discretizamos $\frac{\partial \mathbf{u}}{\partial t} \approx \frac{\mathbf{u}^{n+1}-\mathbf{u}^n}{\Delta t}$, tratamos la difusión implícitamente y la convección explícitamente:
   $$\begin{pmatrix} \frac{1}{\Delta t}M_u + \nu A & B^T \\ B & 0 \end{pmatrix} \begin{pmatrix} \mathbf{u}^{n+1} \\ p^{n+1} \end{pmatrix} = \begin{pmatrix} \frac{1}{\Delta t}M_u \mathbf{u}^n - C(\mathbf{u}^n)\mathbf{u}^n \\ g \end{pmatrix}$$
   Como la matriz del lado izquierdo no cambia con $n$, se factoriza una única vez con `splu`.
2. **Método de Proyección de Chorin-Temam**: desacopla velocidad y presión en tres etapas por paso de tiempo:
   - *Predictor*: $\mathbf{u}^* = \mathbf{u}^n + \Delta t \left(-(\mathbf{u}^n\cdot\nabla)\mathbf{u}^n + \nu\nabla^2\mathbf{u}^n\right)$.
   - *Proyección (Poisson)*: imponiendo $\nabla\cdot\mathbf{u}^{n+1} = 0$ sobre $\mathbf{u}^{n+1} = \mathbf{u}^* - \Delta t\nabla p^{n+1}$ se obtiene $-\nabla^2 p^{n+1} = -\frac{1}{\Delta t}\nabla\cdot\mathbf{u}^*$ (sistema disperso SPD en `CSC` factorizado con `splu`).
   - *Corrección*: $\mathbf{u}^{n+1} = \mathbf{u}^* - \Delta t \nabla p^{n+1}$.

- **Condiciones de frontera e inicial**: cavidad impulsada ($u_x(x,1)=1$, $\mathbf{u}=\mathbf{0}$ en el resto) partiendo de reposo $\mathbf{u}^0 = \mathbf{0}$. En Chorin-Temam, la presión cumple $\frac{\partial p}{\partial n} = 0$ en $\partial\Omega$ con $p(0,0)=0$.
- **Implementación**: [`src/navier_stokes_unsteady.py`](src/navier_stokes_unsteady.py)
- **Interpretación de la gráfica**: los paneles izquierdo y central muestran que ambos métodos (**IMEX** y **Chorin-Temam**) alcanzan prácticamente el mismo campo de velocidades y vórtice en $t = 0.5$. El panel derecho muestra cómo la energía cinética total crece desde $0$ (reposo inicial) hasta estabilizarse en el régimen estacionario.

![Solución de Navier-Stokes No Estacionario 2D](figures/navier_stokes_unsteady.png)

![Animación de Navier-Stokes No Estacionario 2D](figures/navier_stokes_unsteady.gif)

---

## 3. Uso de `scipy.sparse` en los códigos (guía de sintaxis)

En todos los módulos de `src/` se utilizan las siguientes funciones de `scipy.sparse` (`sp`) y `scipy.sparse.linalg`. Si es tu primera vez usándolas, aquí tienes qué significa cada argumento:

1. **Construcción por diagonales (`sp.diags`) y solución directa (`spsolve`)** (`laplace_fdm.py`, `poisson_fdm.py`):
   ```python
   A = sp.diags(
       [main_diag, off_x, off_x, off_y, off_y],
       offsets=[0, -1, 1, -nx, nx],
       format="csr",
       dtype=np.float64,
   )
   u = spsolve(A, b)
   ```
   - `diagonals`: lista de arreglos 1D con los valores de cada diagonal.
   - `offsets`: posición de cada diagonal (`0` = diagonal principal, `-1` = subdiagonal inferior, `+1` = superdiagonal superior, `±nx` = diagonales desplazadas `nx` posiciones).
   - `format="csr"`: formato de salida (Compressed Sparse Row).
   - `dtype=np.float64`: precisión doble (8 bytes por número).
   - `spsolve(A, b)`: resuelve $A u = b$ directamente usando factorización LU dispersa (sin invertir $A$).

2. **Ensamblaje incremental por tripletas (`sp.coo_matrix` → `.tocsr()`)** (`heat_fem.py`, `transport_fvm.py`, `navier_stokes_th.py`):
   ```python
   K = sp.coo_matrix((k_vals, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()
   ```
   - `(k_vals, (rows, cols))`: tres listas/arreglos del mismo tamaño donde el elemento `i`-ésimo coloca el valor `k_vals[i]` en la fila `rows[i]` y columna `cols[i]`.
   - `shape=(n_nodes, n_nodes)`: dimensiones totales de la matriz.
   - `.tocsr()`: convierte de `COO` a `CSR` y **suma automáticamente** los valores que caen en la misma `(fila, columna)` (clave en FEM/FVM cuando varios elementos comparten un nodo).

3. **Sistemas de punto silla en bloques (`sp.bmat`)** (`stokes_th.py`, `navier_stokes_th.py`, `navier_stokes_unsteady.py`):
   ```python
   K_blk = sp.bmat([[F_ff, B_ff.T], [B_ff, None]], format="csr")
   ```
   - `blocks`: lista de listas (como una matriz 2D de submatrices dispersas). `None` indica un bloque de ceros del tamaño compatible.
   - `.T`: transpuesta de la matriz dispersa ($B^T$).
   - `format="csr"`: ensambla todo en una única matriz CSR lista para `spsolve` o `splu`.

4. **Factorización LU reutilizable (`splu`), `LinearOperator`, `cg` y `gmres`** (`stokes_th.py`, `navier_stokes_th.py`):
   ```python
   lu_F = splu(F_ff.tocsc())
   S_op = LinearOperator(
       (n_p, n_p), matvec=lambda v: B_ff @ lu_F.solve(B_ff.T @ v), dtype=np.float64
   )
   p, info = cg(S_op, rhs, rtol=1e-9, atol=1e-12)  # si S es SPD (Stokes)
   p, info = gmres(
       S_op, rhs, rtol=1e-9, atol=1e-12
   )  # si S es no simétrica (Navier-Stokes)
   ```
   - `splu(A)`: calcula la factorización $P_r A P_c = L U$ una sola vez (requiere formato `CSC`, por eso `.tocsc()`). Luego `lu_F.solve(v)` resuelve $F x = v$ muy rápido sin volver a factorizar.
   - `LinearOperator(shape, matvec=...)`: define un operador lineal "sin matriz" dando solo su tamaño `(n_p, n_p)` y la función `matvec(v)` que calcula el producto $S v$.
   - `cg` / `gmres`: métodos iterativos de Krylov que solo necesitan `matvec(v)` para resolver $S p = \text{rhs}$ hasta tolerancia relativa `rtol` y absoluta `atol`; devuelven `(solución, código_estado)` donde `info == 0` indica convergencia exitosa.

---

## 4. Cómo ejecutar el tutorial

1. **Generar todas las gráficas**:
   ```bash
   python3 src/run_all.py
   ```

2. **Ejecutar las pruebas unitarias**:
   ```bash
   python3 -m unittest discover -s tests -v
   ```

3. **Compilar la presentación Beamer** (`slides/tutorial_sparse.tex`, requiere `pdflatex` y `pygments`):
   ```bash
   cd slides && pdflatex -shell-escape tutorial_sparse.tex
   ```
