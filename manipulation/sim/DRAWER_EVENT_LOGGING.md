# Drawer event logging and evaluation rules

Use `sim.drawer_event_logging.DrawerEventTracker` for drawer demonstrations
and policy evaluations. Call `update()` after every MuJoCo physics step; this
keeps transient contact events from being missed. Save the full event list and
the fixed summary fields for every episode, including `false`/`null` when an
event did not occur.

## Common events

- `handle_contact`: first physical contact between the drawer handle geom and
  any geom attached to the Robotiq gripper.
- `handle_release`: handle contact has ended continuously for at least 50 ms.
  The event records time and drawer travel at release.
- `return_to_home`: after the arm has departed by at least 0.08 rad Euclidean
  joint distance, it comes within 0.05 rad of the six-joint home pose.
- `drawer_75_percent_open`: drawer slide reaches 75% of its 0.18 m travel,
  i.e. 0.135 m. This is the task success event.
- `time_limit`: the 25 s episode limit ends before the success threshold.

The default evaluation limit is 25 s. Continue an episode after success until
the time limit so handle release and return-to-home can still be observed.
Every evaluation writes `episodes.csv` with event flags and timestamps,
`events.csv` with event rows, and `steps.csv` with per-control-step state and
action diagnostics. Demonstrations save the same event records in their HDF5
episode and/or adjacent `.events.json` file.
