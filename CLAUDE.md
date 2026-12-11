# Notes for working on Yo-gurt

## A demo has 3 minutes: cut timing costs

A live demo of the robot gets **3 minutes in total**: hearing the order, finding the cups, and every grasp,
carry, pour and put-back. Time is the scarce resource, so every change to how the robot moves or looks
must keep its time cost down:

- **Know what a step costs.** Measure it on the robot (gurt), not on the laptop. The cup detector, the
  stock COCO YOLO11s on the Pi's CPU, takes 0.8–1.1 s per picture (measured 2026-12-11).
- **Look less often, and only with the arm still.** Survey stops every `cups.survey_step_deg` (30°) and
  counts each cup once, at the stop nearest to it. A moving sweep at 20°/s found no cups at all: the
  detector was too slow for it.
- **No waits that do nothing.** A move that ends a few degrees short must not stand still until its
  deadline (`Arm.goto(close_enough_deg=...)`). Don't add settle times, retries, extra looks or slow
  speeds without measuring what they cost against the 3 minutes.
- **Say what it costs.** When a change adds time, say how much per drink.
