# Small interface improvements

Find the moment a reader loses the thread. Pick the smallest change that helps them see or test the difference. Revisit that moment in the rendered lab before adding anything else.

## The reader does not know where to start

| When you see | Try this |
| --- | --- |
| A page of settings before the question | Load one interesting case with the affected object visible. Put rarely changed settings behind “Adjust timing”. |
| “Run experiment” beside several equally loud buttons | Give the next action a visible consequence, such as “Deliver reply 1”. Put replay and reset nearby at lower emphasis. |
| A score with no stakes | Count the actual failures. When the records support it, replace “Accuracy 95%” with “5 of 100 searches showed the previous query”. Link to those five cases. |
| An unfamiliar term in the first question | Show its effect first. “The search waits until you stop typing for 200 ms” can introduce a delay control labelled “Debounce”. |
| A long mandatory tour | Put a one-line cue next to the object it describes. Remove it after the first successful action and make it available through Help. |

## The visual hides what happened

Choose a view in which the decisive fact has a natural position. Test it by covering the summary. A reader should still be able to point to the evidence.

| If the question is | Draw and connect |
| --- | --- |
| **Where does a route first become invalid?** | Replace a count of blocked steps with a grid of the actual cells. Trace the route, stop at the first blocked cell, outline it and label its coordinates. Select that step in the event list too. Preserve scale and origin on retry. |
| **Which event arrived too late?** | Replace a spinner with aligned time tracks. Mark requests and replies with matching IDs. Move one shared cursor, dim future events and show the state at that instant. For order-only data use numbered steps, avoiding invented durations. |
| **Where did a value disappear?** | Replace a final error badge with an input → transform → output trace. Align the same field at each step. Stop at the first observed discrepancy and expand the adjacent raw records. Draw an unrecorded step as a gap. |
| **Where does a rule flip?** | Plot observed cases against the threshold. Put the editable line on the same scale and label the nearest cases on both sides. Test equality explicitly. Distinguish the rule's new choice from an unknown real outcome. |
| **Why do two totals tie?** | Lay out one mark per paired case in a stable order. Separate fixes, regressions, unchanged and ungraded cases. Select a mark to inspect both outcomes. With only totals, show the uncertainty and skip the pairing. |

Give each selection one identity. Selecting a row should move the cursor to the corresponding mark and update the same detail view as selecting the mark. Provide a labelled list or table for keyboard access and exact values.

## The controls change something, but the reader cannot tell what

| When you see | Try this |
| --- | --- |
| An unlabelled slider | Show “Reply delay · 120 ms” beside it. Offer direct numeric input or step buttons for a narrow boundary. Show valid bounds and units. |
| A draggable object with no obvious destination | Outline valid targets during the drag. Offer select-then-place by tap and keyboard. Explain a rejected move beside its target. |
| Too many interacting parameters | Start with one reversible edit. Display the fixed conditions beside it and mark any extra changes in the comparison. |
| Animation races past the key event | Pause just before the transition. Provide previous, next and replay. Show the final change in a static view for reduced motion. |
| Slow recomputation on every keystroke | Preview the input immediately. Mark the last result with the settings that produced it. Commit with “Recompute” and ignore superseded replies. |
| A control changes only a caption | Follow the value into the rule and back to the displayed mark. Check two inputs known to yield different results and one pair that should agree. |
| A wrong answer gets a red cross | Keep their choice in view. Point to the first contradiction, explain the rule that fired and offer “Replay from here”. |
| The answer is always obvious after the reveal | Offer a fresh case with changed details and the cue removed. Ask for a new prediction before showing the result. |

## The comparison is hard to trust

| When you see | Try this |
| --- | --- |
| Two views that rescale independently | Lock units, axis ranges, zoom, sort order and cursor across runs. Show an explicit break if one view needs a different scale. |
| A green “+4” | Write “4 fewer errors, 9 → 5 on the same 30 cases”. State which direction helps. Show individual repairs and new errors separately. |
| A larger score after filtering | Keep “6 shown of 40 eligible” visible. Explain exclusions. Mark an empty selection “No matching cases” and offer “Clear filter”. |
| An apparent improvement after dropping incomplete runs | Compare shared, graded case IDs. Show excluded counts and reasons on each side. Offer the first missing record for inspection. |
| A striking win with no challenge | Put “Show a loss” beside it. If none were observed, say so. A deliberately constructed stress case belongs in a labelled simulation. |
| An irreversible overwrite | Pin a baseline with input or source ID, settings, seed if applicable and result. Name each trial by its change, such as “Delay 80 → 120 ms”. Restore as a new trial. |
| Reset erases the comparison | Separate “Restart this case” from “Clear history”. Say whether trials survive reload. Preserve the original data. |
| A failed run shows the old success | Make failure visible beside the attempted settings. Keep the prior result clearly labelled in history. Offer a retry without counting the failed run as successful. |

## The rendered view feels crowded or fragile

| When you see | Try this |
| --- | --- |
| Every panel has the same emphasis | Give the object being manipulated the most space. Group each control with its consequence. Move raw records into an expandable detail view. |
| Labels require a trip to the legend | Label the lines at their ends. Use shape or line style as well as color. Reserve a distinct outline for the current selection. |
| Values shift sideways on every step | Align numeric columns by units. Use tabular digits and reserve enough room for a minus sign and the longest value. |
| A tooltip covers the interesting point | Put the selected value in a stable caption that also responds to focus and tap. Let a click pin it for comparison. |
| The whole page jumps after reveal | Reserve space near the action for a short finding. Let details grow below. Keep focus on the activating control and announce the settled result once. |
| A narrow screen shrinks both plots beyond recognition | Keep the shared scale and switch between labelled runs at the same cursor position. Keep the difference visible while switching. |
| A dense diagram bleeds past the viewport | Simplify tick labels first. If detail still needs space, constrain scrolling to the diagram and offer “Fit” plus a readable text equivalent. |
| A frame looks good only with demo data | Try the longest label, zero, a negative delta and an unknown value. Verify they remain distinct at phone width and enlarged text. |

### Two options tie but users report different failures

- Keep the whole-batch totals visible when you narrow the list. Give a group with mixed results a shortcut to the first gain and first regression. Show the input that changed and keep the meaning of each color and label stable across both.
- Make the smallest contradictory pair downloadable together. Feed that download through the same command as the original batch. Check the number of cases, both outcomes and the input identities.
- A toggle can look selected without changing the evidence. Exercise every small combination of settings and compare the visible readings with an independent source. For a large control space, include boundaries, a known change and a no-change control. Try a keyboard activation and verify that focus moves to the result when it is off screen.
