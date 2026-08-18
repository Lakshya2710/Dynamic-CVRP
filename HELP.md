The Algorithm Chronicle (Start to Finish)
Here is the exact chronological execution path of the framework from the moment you hit "Enter":

Parsing (Static State): The engine reads the baseline .vrp and .sol files. During this, it calculates the Polar Angle of every customer relative to the depot. This angle is saved to quickly build "Pie Slice" sectors for routes later.

Batch Splicing (Deletions): It reads the events.txt file. All deleted customers are detached from the .sol array. The master problem arrays are shifted (re-indexed) downwards to keep memory strictly contiguous (no empty gaps).

Batch Spawning (Additions): New customers are added to the master arrays. The engine spawns a dedicated, empty "spare route" for every single new customer and places them inside it.

GPU Granular Neighborhoods: The CPU copies the updated X/Y coordinates to the GPU. Thousands of CUDA threads calculate the 20 Nearest Neighbors (NN) for every customer. The GPU passes this correlated list back to the CPU.

Memory Mapping (The Linked List): The CPU allocates the Doubly-Linked List. It wires the customers into their respective routes, assigning virtual Start/End Depots to each route to prevent pointer crashes. It calculates the CircleSector (min/max polar angle) for every route.

VND Phase 1 (Intra/Inter-Route Moves 1-9): The engine loops through customers and their correlated neighbors. It uses a Timestamp Filter (whenLastTestedRI) to immediately skip pairs whose routes haven't changed since the last check. It tests Moves 1-9. If a move is cheaper, it applies it, resets the timestamps, and restarts the loop.

VND Phase 2 (SWAP):* If Moves 1-9 fail to find improvements, it shifts to SWAP*. It uses the Sector Filter to instantly skip routes whose polar "pie slices" don't overlap. For overlapping routes, it uses the ThreeBestInsert cache to rapidly test trading multiple customers.

Export: Once a full loop of Phase 1 and Phase 2 yields exactly 0 cost reductions, the local minimum is reached. The engine writes the final routes to the output files.