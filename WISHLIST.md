# Spinshot Adaptive Lab (`pbmachdoe`) — Wishlist

Future enhancements and physics/feature ideas parked for later phases.

## Physics Simulator
- **Net Top Tape & Cord Dribble Physics:**
  - Model finite ball radius (`2.91"` diameter) contact with the `~2"` top net tape band around the `34"` (center) to `36"` (post) net profile.
  - Model spin-tape tangential impulse so **topspin** grabs and tends to roll/tumble forward over the tape (often dropping short in the kitchen) while **backspin** resists forward roll and tends to pop up or kick back onto the machine side.
  - Add a configurable **net top cable tightness / tension** parameter controlling tape deflection, energy absorption, and rebound restitution (tighter cable = stiffer pop-up / bounce-back; looser tape = more downward sag and dead-ball roll-over).
  - Continue post-contact RK4 flight integration after a tape graze to classify final landing (tumble-over into kitchen/court vs drop/rebound on machine side).

## Visualization & UI
- **Pop-Out 3D Court & Trajectory Viewer:**
  - Interactive pop-out 3D model of the 20×44 ft pickleball court (with kitchen/NVZ lines, baseline, sidelines, and centerline).
  - 3D net mesh/lines showing the 36" posts sagging to 34" at the center.
  - Dimensioned 3D Spinshot ball machine (`12" × 18" × 21.5"` cabinet on `2.5"` base, `8"` midline offset, `5"` setback, `11"` release height) positioned on the baseline.
  - Live 3D trajectory arcs/lines (preview + fired shot history) with orbit/zoom camera controls.
