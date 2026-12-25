# Parallel Common-Sense Audit (Domain-101 Reality Check)

Load this sheet **only** when performing an independent common-sense / domain-fundamentals audit of a manuscript or research proposal. Do not load it during routine drafting.

## Why This Runs in Parallel (Isolation Rule)

Traditional peer review checks internal logic, statistics, and prose — yet even after two rounds of blind peer review and automated number checks, severe real-world blunders survive because both author and reviewer stay inside the paper's framing.

- **Hard Isolation**: Execute this audit in a **fresh, zero-context conversation or read-only subagent** that has never seen the drafting chat history.
- **Source Priority**: Inspect **raw data, station/instrument metadata, analysis scripts, and external ground truth** (maps, coastline/elevation databases, WMO/ISO/discipline standards) *before* accepting any narrative statement in the manuscript.
- **Read-Only Default**: Audit and report first; never edit manuscript files unless the user explicitly approves specific fixes afterward.

---

## The 6 Orthogonal Reality Checks

Work through all six dimensions independently of what the manuscript chooses to discuss:

### 1. Physical Causality & Viewing/Sampling Geometry
- Does the instrument actually observe the **upwind / upstream / source region** for the target phenomenon? Compute the actual wind-direction / flow-direction overlap with the scanned sector or field of view from raw data.
- Check **elevation / altitude parity**: if the paper claims Instrument A misses a shallow/surface layer due to its height ASL/AGL, check whether the reference station sits at the exact same height.
- Check **blind zones, near-field floors, and scattering geometry**: near-field saturation/clutter, minimum detectable range/threshold floors masquerading as "highest accuracy", or solar/satellite forward-vs-backward scattering direction reversals.
- Replace assumed textbook constants (e.g., "assuming 5 m/s advection") with the **actual observed distribution** from the dataset.
- **Synthetic / idealized physical benchmarks**: Never eyeball 2D plan-view composites (`CR` / top-down projections) alone — inspect 3D vertical cross-sections (`Z-X`/`Z-Y`) and programmatically assert domain-101 physical invariants:
  - *Continuity & ground contact*: check for non-physical mid-level concavity/pinches from `max()`-stitching separate Gaussian lobes and for artificial ground-level (`z = 0`) levitation from symmetric mid-altitude Gaussians.
  - *Scale, slope & kinematics*: verify lifetime, horizontal diameter, shear/tilt angles, and split/propagation velocities stay within real physical climatology (or are explicitly bounded and disclosed as diagnostic approximations).
  - *Sensor viewing cone*: check whether uniform full-column grids omit lowest-elevation beam blockage (e.g., 4/3 Earth-curvature blind zones at far range).

### 2. Geography, Coordinates & Compass Naming
- Verify reported latitude/longitude against an independent map source (e.g., OpenStreetMap / DEM / coastline data) without leaking private personal/project details in external queries.
- Within the instrument's **effective detection range**, check what surface actually lies underneath the beam (land/port infrastructure vs. open water, terrain obstacles vs. clear path).
- Check every compass label (`NNE`, `SSE`, `WNW`, `NNW`) against the true azimuth midpoint in degrees.

### 3. Time Base & Diurnal / Seasonal Sanity
- Independently verify whether timestamps are Local Time (e.g., BJT) or UTC using a physical diurnal anchor (e.g., 2-m temperature peaking near 13:00–14:00 LT, solar zenith curve) — never trust a filename or header comment alone.
- Check multi-sensor joins across midnight, year boundaries, and software/format upgrades (e.g., directory named in local time while files are stamped in UTC).
- Check seasonal and diurnal event counts against known regional climatology.

### 4. Definition Self-Consistency & Classical Constants
- Cross-check whether the same physical event (e.g., fog onset, precipitation start, high-humidity non-fog) uses the **exact same threshold and minimum duration** across prose, sample-filtering code, prior-event exclusion, and baseline construction. Run a quick sensitivity check when a code asymmetry is found.
- Verify discipline formula constants and standards (e.g., Koschmieder 2% contrast constant `3.912` vs. WMO MOR 5% contrast constant `2.996`; standard reference manuals matching the actual sensor band rather than a different radar family).

### 5. Sample Attrition Funnel & Undisclosed Screening
- Trace exact counts from raw dataset → QC → precipitation/cloud/missing-data screens → final analyzed sample.
- Flag any screening step that drops **>15%–20%** of target events without disclosure in Methods and Conclusions, and test whether the headline conclusion shifts if excluded events are retained or analyzed separately.

### 6. Discipline Terminology & Operational Reality
- Check domain-specific class distinctions against the data (e.g., `RH >= 95%` with `1–10 km` visibility is *mist*, not *haze*; calling coastal-station fog *sea fog* requires synoptic/SST evidence or explicit caveat).
- Check opening motivation and operational recommendations against real operational practice (e.g., point sensors do *monitoring*, while *warning* relies on forecasters, NWP, and satellites).
- Re-derive any analytical operational rule (e.g., scan time + revisit time rules) for **every** recommended alert mode — confirm a rule derived for complete-sweep alerts does not backfire under sector/mid-sweep alerts.

---

## Audit the Auditor (Self-Correction Rule)

Every check must be grounded in actual numbers computed from raw artifacts, never eyeballed guesses. If checking raw data disproves a critique raised in an earlier review round, **explicitly withdraw that earlier critique** rather than silently dropping it.

---

## Required Output Format (Concise, Problem-First)

Structure the audit report in four short sections anchored to exact line numbers, sections, figures, and computed values:

1. **Must-Fix (Affects Conclusions or Headline Numbers)**: Ranked by severity, each with location, computed evidence from raw data, why it breaks physical/domain sense, and the minimal honest revision.
2. **Should-Fix (Domain Terminology, Undisclosed Attrition, or Secondary Physics)**: Concrete wording/disclosure fixes (suggest exact target-language replacement phrases where helpful).
3. **Verified OK (Passed Checks)**: Brief bullets of checks explicitly run and confirmed sound (timezone peak, RH bounds, seasonal distribution, etc.) so the author knows what was actually audited.
4. **Honest Verification Boundary**: External or site-specific facts that could not be verified locally (e.g., OSM resolution needing on-site confirmation, missing vertical profiles/SST).
