# Soliton simulator

Watch a solitary wave travel, follow two solitons through a collision or explore how a Gaussian pulse evolves. The Python solver generates an interactive HTML viewer, with numerical data and reference solutions embedded in the file. It works offline.

![Two solitons before the collision, with a space–time plot and numerical diagnostics](docs/simulator.png)

## Run it

Use Python 3.10 or newer. From the extracted repository, create a virtual environment and install NumPy, the only runtime dependency.

```sh
python -m venv .venv
```

Activate it in PowerShell with `& .\.venv\Scripts\Activate.ps1` or on macOS and Linux with `source .venv/bin/activate`. Then run

```sh
python -m pip install -r requirements.txt
python simulate.py
```

The original command `python "Soliton 1D sim.py"` also works. Both launchers calculate all three experiments, print a numerical summary and open a temporary HTML file in your default browser. The file path is printed for later use. The files in `viewer/` are templates used by Python.

### Try the collision

1. Select **Two-soliton collision** and press **Play**. With the defaults the waves interact near time 12. Scrub the timeline or select a row of the space–time diagram.
2. Turn on **Initial** to see how far the waves traveled. Enable **Exact** to overlay the analytical profile. The two curves can be almost indistinguishable, so inspect the maximum pointwise error in **Diagnostics**.
3. Use **Save plot** for a labeled PNG or **Frame CSV** for all positions at the current time. The Gaussian experiment has no analytical overlay.
4. Press Space to play or pause, ← and → to step, Home for the first frame and End for the last. Standard keyboard behavior applies inside form controls.

## Reproduce or customize a run

```sh
python simulate.py --html solitons.html
python simulate.py --case single --speed 1.5 --duration 10 --csv single.csv
python simulate.py --case collision --fast 2.4 --slow 0.8 --dt 0.0025 --html pair.html
python simulate.py --case gaussian --width 3 --amplitude 0.7 --html pulse.html --csv pulse.csv
python simulate.py --help
```

Output flags suppress automatic browser launch. Add `--open` to view the exported result immediately. CSV columns are `case,t,x,u,reference,absolute_error`. The last two fields are empty for the Gaussian. The viewer replays computed frames. Run Python again to change the numerical parameters.

| Option | Default | Meaning |
| --- | ---: | --- |
| `--length` | 100 | Periodic interval length |
| `--points` | 512 | Even number of spatial samples |
| `--duration` | 24 | Final simulation time |
| `--dt` | 0.005 | Maximum internal step |
| `--frames` | 241 | Equally spaced saved times including both endpoints |
| `--speed` | 1 | Single soliton speed |
| `--fast`, `--slow` | 2, 0.65 | Collision speeds |
| `--amplitude`, `--width` | 0.9, 4.5 | Gaussian height and standard deviation |

### Python API

```python
from kdv import Config, simulate

run = simulate("single", Config(duration=10, frames=101))
print(run.u.shape)                 # (101, 512)
print(run.times[-1], run.mass[-1])
print(run.error.max())             # largest absolute discrepancy over all frames
```

## Numerical method

The model is the dimensionless Korteweg–de Vries equation

$$
u_t + 6u u_x + u_{xxx} = 0.
$$

The periodic grid contains $N$ samples on $[0,L)$, so the endpoint is represented only once. A real Fourier transform handles spatial derivatives. The solver advances the linear dispersive term with an integrating factor and applies fourth-order Runge–Kutta to the transformed nonlinear term. Writing $6u u_x = 3(u^2)_x$ preserves the zero Fourier mode. The quadratic product uses a two-thirds filter, retaining modes with $|m| < N/3$. Each output interval is divided into equal steps to land exactly on the requested times.

For the single wave, the reference is $u=(c/2)\,\mathrm{sech}^2(\sqrt{c}(x-ct)/2)$ in centered coordinates. The collision uses the exact two-soliton solution, evaluated as twice the second spatial derivative of the log of the tau function. The initial profile is filtered once before integration. The reference is evaluated independently at every saved time.

See [Anco and Willoughby’s analytical solutions](https://lie.ac.brocku.ca/~sanco/solitons/kdv_solitons.php) for the wave profiles and [these Fourier spectral method notes](https://www.math.umd.edu/~mariakc/AMSC661/LectureNotes/spectral.pdf) for integrating factors.

### Validation and limits

```sh
python -m unittest discover -s tests -v
```

The tests cover analytical profiles, convergence when the step is halved, conservation, invalid inputs, exports and both launch paths. The default acceptance thresholds for the largest absolute error across the entire run are $10^{-7}$ for the single wave and $10^{-5}$ for the collision.

- The numerical domain is periodic. The exact profiles live on the real line. Boundary effects, grid resolution and the integration step all contribute to the discrepancy. Increase the interval and point count together to move the seam farther away without losing resolution.
- The space–time colors span the minimum and maximum of each experiment. The horizontal coordinate is position. The vertical coordinate is time, increasing downward.
- Relative drift is the fractional change in the integral of $u^2$ from its initial value. A run stops if the drift exceeds 1% at a saved time or if the field becomes nonfinite. Small drift alone cannot establish accuracy. Compare with a finer grid and smaller step for custom runs.
- The viewer limits exports to four million grid samples across experiments. Use fewer frames or choose a single case for high-resolution work. CSV export avoids that viewer limit.

[MIT license](LICENSE)
