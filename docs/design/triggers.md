# Triggers

`[[triggers]]` (#544) pair a condition on the run with actions. User docs:
[Running and controlling jobs](../guide/running.md#triggers).

## Decisions

1. **Conditions are kexpr expressions of values already reduced.** The
   variables are `t`, `step`, `dt`, `wall` and the latest row of every
   monitor: `[integrals]`, `[[forces]]`, the reductions of `[[probes]]` and
   the values of one-point probes, named `<monitor>_<column>`. kexpr has no
   strings, so a monitor's name is part of the variable name rather than an
   argument (`combustor_MAX_T`). A condition reads what the monitors wrote;
   `max(T, "combustor")` is written as a call but is a monitor too, an
   internal probe (decision 8).
2. **Evaluated on the host after every step, once that step's probes are
   written.** Probes are now written before the scheduled snapshots and
   restarts of the step (their files are independent), so a trigger reads
   this step's values and a restart written at the step carries the state
   after it; a run resumed from it continues exactly. A monitor written every
   n steps keeps its value in between; before its first value a condition
   reading it is false.
3. **Ranks agree by construction.** Probe values live on rank 0, and `wall`
   differs between ranks, so on a distributed mesh rank 0 evaluates every
   condition and broadcasts one byte per trigger; every rank then advances
   the same state machines with the same `t`. Undistributed runs evaluate
   locally. A run without triggers does nothing new: no evaluation, no
   message. Conditions evaluated on the device read rank 0's `wall` from
   the step's time-step reduction instead.
4. **State machine.** A trigger is armed until it fires; it fires once its
   condition has held for `for` seconds of simulated time, counted from the
   step it last turned true (a lapse restarts the clock, the hysteresis
   against chatter). With `repeat`, it re-arms when the condition is false,
   so it fires on each rising edge rather than every step. Restart attributes
   `TRIGGER_<name>_{FIRINGS,ARMED,HOLDING,SINCE,T_FIRST}` carry the state; a
   restart file without them starts the trigger afresh, as does a remap.
   `STEP_LAST` and `T_LAST` (of the last firing) give `mallard ctl status`
   its "fired at" and decide, across a restart, whether the last trigger to
   start or stop the statistics stopped them (by step, then by the order
   triggers act in).
5. **Actions reuse existing paths.** `stop` is a stop reason like `t_stop`
   (final output, a restart, exit status 0); `checkpoint` is the run-control
   checkpoint; `write <prefix>` forces that writer once (time-based writers
   keep their schedule); `start statistics` holds `[statistics]` (and its
   spectra and phases) at `t_start = inf` until the trigger fires, then starts
   them as `t_start` would, so the averages equal those of a run with that
   `t_start` bit for bit (tested), also across a restart (the first firing's
   time is restored). `stop statistics` sets their `t_start` to infinity:
   sampling compares `t > t_start` on the host and the device alike, so no
   sample is taken after that step and the averages keep their values; the
   clocks need no other state. `log` is an event record; `set` calls the
   `mallard ctl set` path (`Solver::apply_setting`), which also checks each
   setting at setup without applying it, so a refused key is an input error.
6. **Record.** Each firing is a log line and an `event` record of kind
   `trigger` with the trigger's name, firing count and the values its
   condition read, so a reader can see why it fired.

7. **Landing on time conditions.** The constants a condition compares `t`
   with are read off its bytecode (`VAR t, CONST c, <comparison>` or the
   mirror), not from the text, so constant folding and parentheses do not
   matter. While a trigger can still fire (armed, or `repeat`), the next such
   time joins `t_stop` and the time-based outputs in `next_target_time`, which
   shortens the step to end there; it is rounded up to the next `rtype` so
   that `t >= c` holds at the landing. With steps queued on the device, the
   time is also a horizon (`step_horizon`) at which the host takes over and
   moves on to the next one, as for `t_stop`, since the device's target is the
   one the host set. A condition's `t` compared with anything else (`t - c`)
   is not analyzed. The same analysis lets `mallard check` decide conditions
   of `t` alone: constant between the compared times, they are evaluated at
   each and between each two up to `t_stop` (`W-TRIGGER-NEVER`).

8. **Region reductions in conditions.** `max(T, "domain")` names a reduction
   over a region in the condition itself. Before kexpr compiles it, each
   such call (a reduction's name, a field and a quoted region) becomes a
   variable: the value of an internal probe of that region, one per region
   with the union of the fields and reductions its calls read, written every
   step. The internal probe is an ordinary region probe in every other way,
   so the step graph stages and reduces it on the device (a trigger reads
   it) and the values are those a `[[probes]]` entry of the region gives,
   bit for bit; it writes no file and is not listed, recorded or set by
   `mallard ctl set`. A call no probe of the region can give (a vector, an
   unknown field or region) is an input error of the condition. Inputs
   without such calls add no probe.

9. **The run's limits are built-in triggers.** `[run] n_steps`, `t_stop`
   and `t_wall_stop` are triggers whose condition compares the step, `t` or
   the wall time with the limit and whose action is `stop`. `Triggers` owns
   them (`Triggers::Limits`) next to the `[[triggers]]` entries: it reads
   them, decides whether one holds (`reached`, called by `stop_reason`), gives
   `mallard ctl set` and a trigger's `set` their path (`set_limit`) and lists
   them with the entries that stop (`stop_conditions`). They keep the limits'
   semantics, which a `[[triggers]]` condition does not have, so that every
   run stops at the same step with the same state as before: `t_stop` holds
   within a relative round-off of it and a step lands on `t_stop` itself
   (not the next `rtype`), with the step horizon at `t_stop_reached`;
   `t_wall_stop` is requested of every rank and acted on after the next step,
   with its own outcome (`wall_time_limit`). They are evaluated on the host
   with the comparisons the limits always took: no kexpr program, no device
   kernel, no broadcast. They are not `[[triggers]]` entries anywhere a user
   sees them: the resolved input keeps the `[run]` keys (so output files'
   run blocks do not change), and restart files and the trigger lines of
   `mallard ctl status` hold no state for them, since they have none.

## Measurements

A 2D case (38,400 triangles, MUSCL, 400 steps, a 50-point and a 400-point
line probe, forces and integrals; no triggers) gives the same probe,
reduction, force and integral rows, bit for bit, as `main` before this
change; stepping time over three alternating runs on 2 threads of a loaded
machine was 4.52 s (`main`) and 4.59 s (this change), within the run-to-run
spread of 4.15-5.06 s.

## Not done

- Particle counts, run-health values and a steady-state test
  (`change(q, over = ...)`) in conditions (#1550).
