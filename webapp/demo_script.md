# AI Firefighter - burn monitor demo script

Narration for driving the burn monitor replay console. Bold is the action on
screen, plain text is what is said.

Run it locally first:

    python3 -m http.server --directory webapp 8000
    # then open http://localhost:8000/monitor.html

---

**[open on the console, pick a plot 2 flight]**
"This is the burn monitor. It replays our pipeline's output window by window, the way it would run on a live drone feed. These are the real Florida drone frames. Plot 2 is a held-out plot the gate never trained on."

**[toggle the thermal overlay on, then off]**
"Thermal is the truth layer. Each window is 8 RGB frames plus the thermal readings, the hot area and the hottest pixel."

**[press Play decision on a confident window]**
"The decision model outputs a call and a next action. The gate checks three things: confidence at least 80 percent, the call is not 'unclear', and it does not contradict the thermal camera. All pass, so we take the fast path and the model's call is final. No second model, no extra compute."

**[scrub to an escalated window; the Qwen node lights up]**
"Here the top probability is under 80 percent, so the gate escalates. Qwen re-inspects each frame with its own tool calls, decide per frame then finish, and writes the brief. When its text contradicts the measurements, the measurements win, that is the correction line."

**[scrub to the last window of the flight; the report fills in]**
"At the end of a flight the right column becomes the end-of-burn report: timeline, spread, limitations, written by Qwen under a strict schema and checked by code."

**[flip the decision model from groundhog-1 fine-tuned to bison]**
"Same pipeline, different gate. The fine-tuned groundhog-1 decides most windows itself; bison hedges and sends far more to the deeper look. Same accuracy on the burn, but slower. That is the speed and cost knob."

---

Headline numbers: the fine-tuned groundhog-1 (an experiment; its weights are not released) called every burn window with ground truth right
(123 of 123) and every held-out plot 2 window (76 of 76), deciding 155 windows
itself and sending 15 to the deeper look; the whole burn runs in about 32 minutes.
