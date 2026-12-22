# Nonsmooth continuation in Kron ECS

| Scope | Event coordinates and solve |
| --- | --- |
| Flat | Schur on the retained grid and active controls, including local P/Q, remote groups, distributed slack, plants and interchange |
| Live, depth $D$ | Recursive elimination of tie, scalar and selected event derivatives in every live world |
| NativeGlobal | Fixed CSC layout on a v2 host, including `FlattenAll`. No border or custom slots. Live subdomains require Schur or flattening |
| Local devices | VSC current, modulation, DC and Volt-VAR limits, PCC voltage control, storage droop, P/Q windows and the priority capability circle |

## Choosing a continuation mode

`KronCpfKernel::run_nonsmooth(&opts)` and `AugmentedStudy::run_cpf` use
`EventMode::FastBounce` by default. The study keeps the certificates in
`last_cpf_events()`. To resolve individual crossings, call
`kernel.run_nonsmooth_with_mode(&opts, EventMode::ExactEvents)`.

* **FastBounce** applies one free Box-MCP corrector at the requested tolerance
  per ordinary trial. A scalar KKT reduction and compact face codes remain
  active across live worlds. Regular switches can occur in batches without
  individual event records. A failed trial or a loading reversal with a
  changed face requires a frozen screen from the incident checkpoint. The
  event ports are disabled again before computing the outgoing sample's tangent.
* **ExactEvents** screens every step. Event certification uses the smaller
  of the requested tolerance and $10^{-10}$. This tolerance also applies to
  ordinary steps in this mode.

For a smooth reversal, FastBounce maximizes the cubic Hermite interpolant
in the incoming hyperplane coordinate. The interpolated voltage and loading
are estimates. The event residual and optional spectra describe the corrected
lower endpoint. ExactEvents locates the zero of the loading tangent with a
bracketed secant iteration with inverse quadratic interpolation. `EventReport::snb_iterations` counts
the interior correctors. In either mode read `nose.lambda` for the reported
nose. The legacy `lambda_max()` takes a maximum over accepted samples.

Spectral diagnostics require `opts.track_spectral = true` in either mode.
Leaving it off omits all three singular values, including at a LIB or SNB.
The directional solver uses small pivoted LU and QR systems for chart
conditioning and support consistency, independently of spectral tracking.

Each audit corresponds to one accepted sample. The base uses fixed loading.
All subsequent samples require a free Box-MCP solve, a small hyperplane
residual, and the unit-gain median evaluated on the physical quantities.
Release is enabled for the run. A located switch's `accepted_index`
identifies the first certified outgoing sample. An active-power endpoint
has no outgoing sample. Use `EventReport::boundary` to distinguish it from
an ambiguous or degenerate direction. The legacy termination enum has no
variant for these boundaries.

Run `cargo test --release --lib benchmark_modes -- --ignored --nocapture --test-threads=1`
with or without `--features klu` before the test filter. Each row reports
the median of five timed traces after one warm-up. Timing starts with
the base solve, includes retries and event localization, and excludes
case loading and host construction. Steps exclude the base sample.

## Event ports

The device systems publish sparse rows and columns in the physical solve
order, $[x_0,u]$ for Schur and $[x_0,x_{dyn},z]$ for NativeGlobal.
A port ID includes the ordered child ElementIds from the root to the owner
and the world-local entity. The channel and member
disambiguate multiple limits on the same entity. Member zero is the
aggregate actuator. On the incoming manifold, positive $h$ denotes violation.
For a regulating actuator $m$, the upper and lower guards are $m-u$ and
$l-m$. On a bound they become $x-x_\star$ and $x_\star-x$, respectively.
The affine correction carries eliminated Newton residuals into the event
equation. An event is critical when $|h|\le\epsilon_a+s_i\epsilon_r$.

The frozen corrector brackets crossings before acceptance. A candidate
event replaces the last hyperplane equation. A violated guard at the
root shortens the bracket. Critical regulating voltages use temporary
identity rows in the incident linearization. The final host residual check
precedes factorization, so the converged root gets one numeric factorization
to supply all incident solutions. The directional pass uses those solutions.

## Direction and certificate

With loading oriented along the incoming tangent, the local equations are

$$A\,dx+p\,d\ell+E\eta=0,\qquad
w=(I+L)\eta-R\,dx-g\,d\ell.$$

The device's direct term includes the identity. Eliminated local variables
also contribute recovery coefficients for the predictor. Solving the block
$[-p,E]$ yields $v$ and $X$, hence $\delta=Rv+g$ and $M=I+L+RX$.
The chart fixes $a^T[\delta\,d\ell-(M-I)\eta]=1$ with $a^T\delta=1$.
For a single crossing, $\eta=\delta$ and $d\ell=M_{11}$. For multiple
crossings the solver enumerates complementary supports of the transformed
matrix. A signed log-determinant ratio verifies the loading rate before
unit normalization. The test oracle solves for all rates, including
$d\ell$, in one independent system for each possible support.

## Live subdomains

Build the composite with `SubstructurePolicy::DualKron` and install
`CpfBorderPlugin` on the root. Child worlds install event registration
through their boundary plugin. A frozen equivalent contributes its stored
linear response only. It has no live events or internal CPF coordinates.

The scratch columns store $d_0=-A_c^{-1}R_c$ and
$[X_B,X_G,X_E]=A_c^{-1}[B_c,G_c,E_c]$. The interface block $B_c$
contains tie voltage and external scalar columns. Only the incident
linearization at a located root appends the selected subtree's $E_c$
columns. The same Schur factor solves every column. A singular child
block cannot certify this elimination.

$$
\begin{aligned}
H_p' &= H_p-H_c X_B, & H_\lambda' &= H_\lambda-H_c X_G,\\
E_p' &= E_p-C_c X_E, & L' &= L+H_c X_E,\\
r_h' &= r_h+H_c d_0, &
dx_c &= d_0-X_B dx_p-X_G d\lambda-X_E\eta.
\end{aligned}
$$

For tangents $d_0=0$. The diagonal of $I+L'$ is stored in `direct`
and the off-diagonal entries in `coupling`. Raw sensor values stay
separate from the affine correction. The unit-gain audit takes the
maximum of the physical KKT errors in all live worlds.

`EventRecord::outgoing` and point voltages use depth-first bus order,
visiting siblings by increasing subdomain ID and preserving local
original indices. The arc equation includes descendant voltages
through the same row elimination. Use `FlattenedCompositeMap` to
match buses if the attachment order differs from the ID order.

## Data and scope

The IEEE 118 tests use the repository CSV fixture. The IEEE 300 fixture
uses the installed pandapower 3.4.0 case300 JSON tables sorted by numeric
index, on 100 MVA. The CSV conversion preserves the ratio taps and the
constant-PQ loads. IEEE 300 starts at $\lambda=0.7$.

## Native and device equations

NativeGlobal replaces its final arc row with $(H,H_\lambda)$ and uses
$-(h+r_h)$ as the right hand side. At the root the final row fixes
$d\lambda=1$. The tangent solve supplies $-A^{-1}p$ and the same numeric
factor solves $[E;0]$. Pinned columns retain their couplings for these
solves. The outgoing step writes back to the original dynamic and actuator
slots. Only the small directional problem depends on the critical set.

For VSC, the local block solves $A_c dz+B_c ds=b_j\eta_j$.
An entering upper face prescribes $d\mu=\eta$, a releasing one
$dg=-\eta$. Lower DC faces reverse the signs. Eliminating $dz$ gives
$H=h_s-h_zA_c^{-1}B_c$ and the direct response $-h_zA_c^{-1}b_j$.
Both local solvers freeze the same faces. Newton-Schur also recovers
the multiplier steps and carries the local residual into the event row.
In event CPF the existing PCC command coordinate closes the reactive
stationarity equation with $V-V_{set}+(\lambda_q-Q_{ac})/V=0$.
This gives exact voltage regulation in the interior and a multiplier
response on the boundary without a large trial Q command.

Storage holds SOC fixed. The primary axis is clipped first. At circle
entry the guard is $(P^2+Q^2-S^2)/2$ and the normal is $(P,Q)$.
The direct coefficient is the magnitude of the secondary power.
On the active circle $P\,dP+Q\,dQ=0$. At a moving pole the local
elimination loses rank and the trace reports `DegenerateEvent`.
Coincident droop knots contribute a single net slope jump.

## Acceptance

Run `cargo test --lib kron_ecs` and the `cpf`, `v2_core` and
`gfem_subdomains` integration suites with defaults and with
`--features klu`. The backend tests check empty native border tables at
every evaluation, one symbolic build per fixed topology, event roots
and multi-event matrices within $10^{-10}$, and outgoing voltages and
direction ratios within $10^{-9}$. The device tests also halve the
predictor step and check the resulting fourfold reduction of the
independently evaluated AC mismatch. No smooth step adds event unknowns.
