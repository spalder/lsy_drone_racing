// Build: typst compile controller.typ     Figures: python writeup/figures.py (from night/, PYTHONPATH=.)
#set document(title: "A learned racing controller for level 3")
#set page(paper: "a4", margin: (x: 1.9cm, top: 1.6cm, bottom: 1.5cm), numbering: "1 / 1")
#set text(font: "Libertinus Serif", size: 9.8pt, lang: "en")
#set par(justify: true, leading: 0.56em, spacing: 0.78em)
#set list(indent: 0.2em, body-indent: 0.5em, spacing: 0.62em)
#show heading.where(level: 1): set text(size: 18pt)
#show heading.where(level: 2): it => block(above: 1.15em, below: 0.6em, text(size: 11.8pt, it.body))
#show figure.caption: set text(size: 8.6pt)
#show figure.caption: set par(justify: false)
#show raw: set text(size: 8.4pt)
#set figure(gap: 0.5em)

#let rule = 0.5pt + luma(175)
#let tab(..args) = {
  set text(size: 8.9pt)
  set par(justify: false, leading: 0.5em)
  table(stroke: (x, y) => (bottom: if y == 0 { 0.8pt + black } else { rule }), inset: (x: 4pt, y: 3.4pt), ..args)
}
#let stat(value, label) = [
  #set par(justify: false, leading: 0.45em)
  #text(size: 17pt, weight: "bold", value) \ #text(size: 8.6pt, fill: luma(70), label)
]

= A learned racing controller for level 3
#v(-0.45em)
#text(fill: luma(80))[Autonomous drone racing, `lsy_drone_racing` #h(0.4em)·#h(0.4em) 19 December 2026]

The controller is a small neural network that flies the whole level-3 course: five gate passes among four gates and four poles, in a new random layout every time, with true positions that only become visible within 0.7 m. On 8,192 unseen tracks in the official simulator it finished *99.83 %*. It learned this from scratch, in simulation only, in 2.6 hours of training. *It has not flown on a real drone, and it is not ready to:* it crosses the finish line too fast to stop safely, and it is less reliable on tight layouts (see _What is missing for the real drone_).

#v(0.5em)
#grid(columns: (1.15fr, 1fr, 1fr, 1fr), column-gutter: 10pt,
  stat([99.83 %], [of tracks finished; \ 14 crashes in 8,192]),
  stat([6.1 s], [median lap; \ 90 % take under 7.0 s]),
  stat([0], [illegal gate crossings \ in those 8,192 flights]),
  stat([0.3 ms], [to compute a command; \ 20 ms are available]),
)

== How it flies

Fifty times a second the network reads 112 numbers and returns a tilt and a thrust, which the drone's attitude controller carries out. There is no planned path and no optimisation in flight. It uses only what the official environment provides: the nominal pose of a gate or pole until the drone has been near it, the true pose afterwards.

#tab(columns: (auto, 1fr, auto), align: (left, left, right),
  table.header([*Input*], [*Content*], [*Numbers*]),
  [Own motion], [velocity, attitude, rotation rates, height], [12],
  [Target gate], [relative position, tilt, whether its true pose is known], [9],
  [Other gates], [the next two in the race order; the three that are not the target, as obstacles], [30],
  [Poles], [position of each, and by how much the current course and the straight line to the gate miss it], [44],
  [Race progress], [which of the five passes is next], [5],
  [Memory], [its last four commands, so that it can allow for delay], [12],
)

All positions and directions are expressed *from the point of view of the target gate*. A left turn into gate 1 and a left turn into gate 4 then look the same, so what is learned on one leg carries over to the others. The network has three hidden layers (512, 512 and 256 units; 453,000 weights). It can command up to 52° of tilt and keeps yaw at zero.

#figure(image("flights.svg", width: 100%), caption: [The controller on three random tracks (the first three of a fixed seed, not selected), seen from above. Square: start. Arrow: finish. Black bars: gate frames, passed in the order 1, 2, 3, 4, 2. Rings: poles. Dashed: the lab's safety box, 5 × 3 m.])

== How it was trained

The method is PPO, a standard reinforcement learning algorithm, with 65,536 simulated drones flying at once on one RTX 3090. To make that possible, the level-3 simulation was rewritten to run entirely on the GPU and checked against the official one step by step (position error below 1 µm per step). Training took 24.5 billion steps, or about 15 years of flight time. The reward is simple:

#tab(columns: (1fr, 1fr, 1fr, 1fr, 1.25fr), align: center,
  table.header([*Progress to gate*], [*Gate passed*], [*Finish*], [*Time*], [*Failure*]),
  [+3 per metre], [+5], [+10], [−5 per second], [−60, and the flight ends],
)

Failure means a crash, leaving the safety box, flying above 1.55 m (over the poles), crossing a gate illegally, or taking more than 3 s to reach the next gate. Small penalties discourage near misses, fast rotation and jerky commands. Training went through four stages, each continuing from the one before:

#tab(columns: (auto, auto, 1fr, auto, auto), align: (left, right, left, right, right),
  table.header([*Stage*], [*Time*], [*What was new*], [*Finished*], [*Median lap*]),
  [1. Basics], [4 min], [The reward above, without the time term and with a failure cost of 20], [96.4 %#super[a]], [7.2 s#super[a]],
  [2. Blind spots], [30 min], [A quarter of all flights start on tracks that the current controller fails], [99.78 %], [6.16 s],
  [3. Robustness], [45 min], [Random delay (up to 60 ms), wind, gusts, thrust errors (±20 %), tilt error, sensor noise; command memory], [99.83 %], [6.64 s],
  [4. Speed], [75 min], [The time term; failure cost raised to 60], [99.90 %], [6.08 s],
)
#v(-0.35em)
#text(size: 8.6pt)[Stages 2–4: the same 4,096 official tracks, so the differences in completion are within chance. They are not the 8,192 tracks of the headline result, which were used only once, at the end. #super[a] Measured in the rewritten simulator.]

== What made the difference

#grid(columns: (1fr, 6.9cm), column-gutter: 14pt,
  [
    *Crashes were blind spots, not bad luck.* At 96 % completion, 3.4 % of the tracks caused 83 % of all failures, and repeated flights crashed at the same spot, typically within 1.5 cm. Showing the controller every true position from the start did not help. Yet five separately trained controllers failed on _different_ tracks, and only 1 track in 4,096 defeated them all.

    So the tracks were flyable, and the controller needed practice on the ones it got wrong. Every 100 updates it now flies 65,536 new tracks, and those it fails go into a practice pool. With equal training, this cut failures from 2.0 % to 0.7 %.

    *The recipe is repeatable.* A single 60-minute run from scratch with another random seed reached 99.46 % (2,048 official tracks).
  ],
  [
    #tab(columns: (1fr, auto), align: (left, right),
      table.header([*Change (3-minute runs)*], [*Finished*]),
      [Starting point], [73 %],
      [Learn from mirrored copies too], [84 %],
      [Look further ahead (discount 0.998)], [80 %],
      [Four times as many drones], [79 %],
      [Failure cost 20 instead of 5], [75 %],
      [*All four together*], [*94 %*],
      [Tell it the drone's true mass], [68 %],
      [Strong penalty for near misses], [61 %],
    )
    #v(-0.35em)
    #text(size: 8.6pt)[One run each, 4,096 tracks, rewritten simulator.]
  ],
)

== How much it tolerates

#figure(image("robustness.svg", width: 91%), caption: [Share of tracks finished within all rules, one disturbance at a time (2,048 tracks each, rewritten simulator). \* Harsher than anything seen in training. For scale: 100 mN is almost a quarter of the drone's weight.])

With a different drone model in the official simulator, one identified from flight data and never used in training, it finished 99.8 % of 1,024 tracks.

== What is missing for the real drone

The controller meets the course's formal rules, but two things need more training before it should fly.

#tab(columns: (auto, auto, 1fr), align: (left, left, left),
  table.header([*Requirement*], [*Status*], [*Basis*]),
  [Course rules], [Met], [`Controller` interface untouched; only the controller file and control mode differ from `level3.toml`],
  [Speed and packages], [Met], [0.3 ms per command; needs nothing beyond NumPy],
  [Sensor conventions], [Met], [The lab's estimator gives rotation rates in the same frame as the simulator (source code)],
  [Tumble cut-off], [Met], [Motors stop after 1 s below 0.5 g along the drone's axis; longest in 4,096 flights: 0.2 s],
  [*Stopping after the finish*], [*Missing*], [Crosses the last gate at 4.1 m/s (median; 8.3 m/s at most)],
  [*Tight layouts*], [*Missing*], [90.5 % on the fixed level-2 track (2,048 flights), which it never trained on],
  [Lab set-up], [To do], [Code on the lab computer, drone ID and radio channel; nothing has been run with the real system],
)

*Stopping.* After the last gate the lab's script takes over at once and steers for a point 1 m ahead. From 4.1 m/s, the drone would first run an estimated 2.7 m past the gate, but the edge of the safety box is typically only 0.9 m away. The controller gets no further say, so it has to _arrive_ slowly. That means retraining with a limit on finish speed, at some cost in lap time.

*Tight layouts.* Level 2 is graded too. Real level-3 tracks are set up by hand, so they may also be tighter than the simulator's random ones. The remedy is to train on level 2 and on tighter layouts as well.

*First flights.* Ask the lab how much free space there is beyond the safety box. Then fly level 2 without gates (`real_track_objects = false`; the script refuses this for level 3), then level 2 with gates, then level 3.

== Other limits

- *Gusts* are the weakest point in the tests above: 82 % at 60 mN.
- *The last leg*, back to gate 2, caused 10 of the 14 crashes. The drone often arrives behind that gate and has to turn around.
- *More speed costs reliability.* A version pushed to 5.1 s laps finished only 95 %.

== Running it

#grid(columns: (auto, 1fr), column-gutter: 10pt, row-gutter: 5pt,
  [Simulator:], [`python scripts/sim.py --config level3_night.toml --render True`],
  [Lab, once ready:], [`python scripts/deploy.py --config level3_night.toml`],
  [Files:], [`lsy_drone_racing/control/night_racer.py` and `.npz` (weights); training code and log in `night/`],
)
