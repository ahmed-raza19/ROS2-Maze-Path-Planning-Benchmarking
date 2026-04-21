'''
> Purpose :
Module to perform pathplanning from source to destination using provided methods.
                                                                         [DFS,DFS_Shortest,Dijisktra,Astar]

> Usage :
You can perform pathplanning by
1) Importing the class (bot_pathplanner)
2) Creating its object
3) Accessing the object's function of (find_path_nd_display). 
E.g ( self.bot_pathplanner.find_path_nd_display(self.bot_mapper.Graph.graph, start, end, maze,method="a_star") )


> Inputs:
1) Graph extracted in mapping stage
2) Source & Destination
3) Maze Image
4) Method to Use [DFS,DFS_Shortest,Dijisktra,Astar]

> Outputs:
1) self.path_to_goal      => Computed Path from Source to destination [List of Cordinates]
2) self.img_shortest_path => Found path Overlayed (In Color) on Image

Author :
Haider Abbasi

Date :
6/04/22
'''
import cv2
import matplotlib
import numpy as np
from numpy import sqrt

#--------------------------------------------------------------------
import time
import tracemalloc

matplotlib.use('Agg')  # Non-interactive backend (no GUI window needed)
import matplotlib.pyplot as plt
#--------------------------------------------------------------------

from . import config
class bot_pathplanner():

    def __init__(self):
        self.DFS = DFS()
        self.dijisktra = dijisktra()
        self.astar = a_star()

        # what I did---------------------------------------------------------

        self.bfs = BFS()
        self.gbfs = GBFS()
        self.bds = BidirectionalSearch()

        self.benchmark_completed = False

        #--------------------------------------------------------------------
        self.path_to_goal = []
        self.img_shortest_path = []
        self.choosen_route = []
        

    @staticmethod
    def cords_to_pts(cords):
      return [cord[::-1] for cord in cords]

    #---------------------------------------------------------------------
    def run_benchmark(self, graph, start, end):
        """Run all 7 algorithms, collect metrics, print table, save as image."""

        results = []

        # ── Define all 7 algorithms ──
        algo_list = [
            "DFS",
            "DFS_Shortest",
            "Dijkstra",
            "A-Star",
            "BFS",
            "GBFS",
            "Bidirectional",
        ]

        for name in algo_list:

            # ── Measure Time & Memory ──
            tracemalloc.start()
            start_time = time.time()

            # Each algorithm has a different API, so we handle them individually
            if name == "DFS":
                DFS.nodes_visited = 0  # reset counter
                paths = self.DFS.get_paths(graph, start, end)
                path = paths[0] if paths else []
                nodes_exp = DFS.nodes_visited

            elif name == "DFS_Shortest":
                DFS.nodes_visited = 0  # reset counter
                paths_n_costs = self.DFS.get_paths_cost(graph, start, end)
                paths = paths_n_costs[0]
                costs = paths_n_costs[1]
                min_cost = min(costs)
                path = paths[costs.index(min_cost)]
                nodes_exp = DFS.nodes_visited

            elif name == "Dijkstra":
                dij = dijisktra()  # fresh instance so state is clean
                dij.find_best_routes(graph, start, end)
                path = dij.shortest_path
                nodes_exp = dij.dijiktra_nodes_visited

            elif name == "A-Star":
                ast = a_star()  # fresh instance
                ast.find_best_routes(graph, start, end)
                path = ast.shortest_path
                nodes_exp = ast.astar_nodes_visited

            elif name == "BFS":
                bfs_tmp = BFS()  # fresh instance
                bfs_tmp.find_best_routes(graph, start, end)
                path = bfs_tmp.shortest_path
                nodes_exp = bfs_tmp.bfs_nodes_visited

            elif name == "GBFS":
                gbfs_tmp = GBFS()  # fresh instance
                gbfs_tmp.find_best_routes(graph, start, end)
                path = gbfs_tmp.shortest_path
                nodes_exp = gbfs_tmp.gbfs_nodes_visited

            elif name == "Bidirectional":
                bds_tmp = BidirectionalSearch()  # fresh instance
                bds_tmp.find_best_routes(graph, start, end)
                path = bds_tmp.shortest_path
                nodes_exp = bds_tmp.bds_nodes_visited

            end_time = time.time()
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            exec_time_ms = (end_time - start_time) * 1000
            peak_mem_kb  = peak / 1024
            path_len     = len(path)

            results.append([name, f"{exec_time_ms:.4f}", f"{peak_mem_kb:.2f}", str(nodes_exp), str(path_len)])

        # ── Print to terminal ──
        header = f"{'Algorithm':<18} | {'Time (ms)':<12} | {'Peak Mem (KB)':<15} | {'Nodes Expanded':<16} | {'Path Length':<12}"
        sep    = "-" * 85
        print("\n" + "=" * 85)
        print("AUTOMATED PERFORMANCE BENCHMARK")
        print("=" * 85)
        print(header)
        print(sep)
        for row in results:
            print(f"{row[0]:<18} | {row[1]:<12} | {row[2]:<15} | {row[3]:<16} | {row[4]:<12}")
        print("=" * 85)

        # ── Save as matplotlib table image ──
        col_labels = ["Algorithm", "Time (ms)", "Peak Mem (KB)", "Nodes Expanded", "Path Length"]

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.axis('off')
        ax.set_title("Maze Solver — Algorithm Performance Benchmark", fontsize=16, fontweight='bold', pad=20)

        table = ax.table(
            cellText=results,
            colLabels=col_labels,
            cellLoc='center',
            loc='center'
        )
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1.2, 1.8)

        # Style the header row
        for j in range(len(col_labels)):
            table[(0, j)].set_facecolor('#4472C4')
            table[(0, j)].set_text_props(color='white', fontweight='bold')

        # Alternate row colors
        for i in range(1, len(results) + 1):
            color = '#D9E2F3' if i % 2 == 0 else '#FFFFFF'
            for j in range(len(col_labels)):
                table[(i, j)].set_facecolor(color)

        plt.tight_layout()
        fig.savefig("/root/ROS2-Path-Planning-and-Maze-Solving/path_planning_ws/src/maze_bot/maze_bot/benchmark_results.png", dpi=150, bbox_inches='tight')
        plt.close(fig)

        # Save results to text file
        with open("/root/ROS2-Path-Planning-and-Maze-Solving/path_planning_ws/src/maze_bot/maze_bot/benchmark_results.txt", "w") as f:
            f.write("=" * 85 + "\n")
            f.write("AUTOMATED PERFORMANCE BENCHMARK\n")
            f.write("=" * 85 + "\n")
            f.write(f"{'Algorithm':<18} | {'Time (ms)':<12} | {'Peak Mem (KB)':<15} | {'Nodes Expanded':<16} | {'Path Length':<12}\n")
            f.write("-" * 85 + "\n")
            for row in results:
                f.write(f"{row[0]:<18} | {row[1]:<12} | {row[2]:<15} | {row[3]:<16} | {row[4]:<12}\n")
            f.write("=" * 85 + "\n")


        print("\n✅ BENCHMARK COMPLETE! Table image saved to: benchmark_results.png")
        print("Continuing to start the robot in 5 seconds...")
        # time.sleep(5)

            # ── Save bar charts ──
        save_dir = "/root/ROS2-Path-Planning-and-Maze-Solving/path_planning_ws/src/maze_bot/maze_bot/"
        colors = ['#E74C3C', '#E67E22', '#3498DB', '#2ECC71', '#9B59B6', '#1ABC9C', '#F39C12']
        algo_names = [r[0] for r in results]
        
        chart_data = [
            ([float(r[1]) for r in results], 'Execution Time Comparison', 'Time (ms)', 'chart_time.png'),
            ([float(r[2]) for r in results], 'Peak Memory Usage Comparison', 'Memory (KB)', 'chart_memory.png'),
            ([int(r[3]) for r in results], 'Nodes Expanded Comparison', 'Nodes Expanded', 'chart_nodes.png'),
            ([int(r[4]) for r in results], 'Path Length Comparison', 'Steps', 'chart_path.png'),
        ]

        for data, title, ylabel, fname in chart_data:
            fig2, ax2 = plt.subplots(figsize=(10, 5))
            bars = ax2.bar(algo_names, data, color=colors[:len(algo_names)])
            ax2.set_title(title, fontsize=14, fontweight='bold')
            ax2.set_ylabel(ylabel)
            ax2.spines['top'].set_visible(False)
            ax2.spines['right'].set_visible(False)
            ax2.grid(axis='y', alpha=0.3, linestyle='--')
            for b, v in zip(bars, data):
                label = f'{v:.2f}' if isinstance(v, float) else str(v)
                ax2.text(b.get_x() + b.get_width()/2, b.get_height(), label,
                         ha='center', va='bottom', fontsize=9, fontweight='bold')
            plt.tight_layout()
            fig2.savefig(save_dir + fname, dpi=150, bbox_inches='tight')
            plt.close(fig2)

    #---------------------------------------------------------------------


    def draw_path_on_maze(self,maze,shortest_path_pts,method):
        
        maze_bgr = cv2.cvtColor(maze, cv2.COLOR_GRAY2BGR)
        self.choosen_route = np.zeros_like(maze_bgr)

        rang = list(range(0,254,25))
        
        depth = maze.shape[0]
        for i in range(len(shortest_path_pts)-1):
            per_depth = (shortest_path_pts[i][1])/depth

            # Blue : []   [0 1 2 3 251 255 251 3 2 1 0] 0-depthperc-0
            # Green :[]     depthperc
            # Red :  [] 100-depthperc
            color = ( 
                      int(255 * (abs(per_depth+(-1*(per_depth>0.5)))*2) ),
                      int(255 * per_depth),
                      int(255 * (1-per_depth))
                    )
            cv2.line(maze_bgr,shortest_path_pts[i] , shortest_path_pts[i+1], color)
            cv2.line(self.choosen_route,shortest_path_pts[i] , shortest_path_pts[i+1], color,3)

        img_str = "maze (Found Path) [" +method +"]"
        if config.debug and config.debug_pathplanning:
            cv2.namedWindow(img_str,cv2.WINDOW_FREERATIO)
            cv2.imshow(img_str, maze_bgr)

        if method == "dijisktra":
            self.dijisktra.shortest_path_overlayed = maze_bgr
        elif method == "a_star":
            self.astar.shortest_path_overlayed = maze_bgr

        # what I did: ---------------------------------------------------

        elif method == "BFS":                                   
            self.bfs.shortest_path_overlayed = maze_bgr
        elif method == "GBFS":                                   
            self.gbfs.shortest_path_overlayed = maze_bgr
        elif method == "Bidirectional":                         
            self.bds.shortest_path_overlayed = maze_bgr

        # ---------------------------------------------------------------

        self.img_shortest_path = maze_bgr.copy()

    def find_path_nd_display(self,graph,start,end,maze,method = "DFS"):

        Path_str = "Path"

        # ---------------------------------------------------------------
        if not self.benchmark_completed:
            try:
                self.run_benchmark(graph, start, end)
            except Exception as e:
                print("=" * 50)
                print(f"BENCHMARK CRASHED WITH ERROR: {e}")
                import traceback
                traceback.print_exc()
                print("=" * 50)
            self.benchmark_completed = True
        # ---------------------------------------------------------------
        
        # # ---------------------------------------------------------------
        # print("\n" + "!"*50)
        # print(f"TRIPWIRE TRIPPED! ALGORITHM REQUESTED: {method}")
        # print("!"*50 + "\n")
        # # ---------------------------------------------------------------


        # if method=="DFS":
        #     paths = self.DFS.get_paths(graph, start, end)
        #     path_to_display = paths[0]
        
        if method=="DFS":
            # ONLY CALCULATE ONCE TO PREVENT ROS 2 LAG
            if not hasattr(self, 'cached_dfs_path'):
                print("Calculating DFS path once...")
                paths = self.DFS.get_paths(graph, start, end)
                self.cached_dfs_path = paths[0]
            
            path_to_display = self.cached_dfs_path

        elif (method == "DFS_Shortest"):
            paths_N_costs = self.DFS.get_paths_cost(graph,start,end)
            paths = paths_N_costs[0]
            costs = paths_N_costs[1]
            min_cost = min(costs)
            path_to_display = paths[costs.index(min_cost)]
            Path_str = "Shortest "+ Path_str

        elif (method == "dijisktra"):
            
            if not self.dijisktra.shortestpath_found:
                print("Finding Shortest ROutes")
                self.dijisktra.find_best_routes(graph, start, end)
            
            path_to_display = self.dijisktra.shortest_path
            Path_str = "Shortest "+ Path_str

        elif (method == "a_star"):
            
            if not self.astar.shortestpath_found:
                print("Finding Shortest ROutes")
                self.astar.find_best_routes(graph, start, end)
            
            path_to_display = self.astar.shortest_path
            Path_str = "\nShortest "+ Path_str
        
        # ----------------------------------------------------------------------------

        elif (method == "BFS"):
            if not self.bfs.shortestpath_found:
                print("Finding Shortest Routes using BFS")
                self.bfs.find_best_routes(graph, start, end)
                print(f"BFS Total Nodes Checked: {self.bfs.bfs_nodes_visited}")
            
            path_to_display = self.bfs.shortest_path
            Path_str = "\nShortest "+ Path_str

        elif (method == "GBFS"):
            if not self.gbfs.shortestpath_found:
                print("Finding Shortest Routes using GBFS")
                self.gbfs.find_best_routes(graph, start, end)
                print(f"GBFS Total Nodes Checked: {self.gbfs.gbfs_nodes_visited}")

            path_to_display = self.gbfs.shortest_path
            Path_str = "\nShortest "+ Path_str

        elif (method == "Bidirectional"):
            if not self.bds.shortestpath_found:
                print("Finding Shortest Routes using Bidirectional Search")
                self.bds.find_best_routes(graph, start, end)
                print(f"Bidirectional Total Nodes Checked: {self.bds.bds_nodes_visited}")

            path_to_display = self.bds.shortest_path
            Path_str = "\nShortest "+ Path_str
        # ----------------------------------------------------------------------------


        pathpts_to_display = self.cords_to_pts(path_to_display)
        self.path_to_goal = pathpts_to_display
        
        if config.debug and config.debug_pathplanning:
            print(Path_str," from {} to {} is =  {}".format(start,end,pathpts_to_display))

        if (method =="dijisktra"):
            if (self.dijisktra.shortest_path_overlayed == []):
                self.draw_path_on_maze(maze,pathpts_to_display,method)
            else:
                if config.debug and config.debug_pathplanning:
                    cv2.imshow("maze (Found Path) [dijisktra]", self.dijisktra.shortest_path_overlayed)
                else:
                    try:
                        cv2.destroyWindow("maze (Found Path) [dijisktra]")
                    except:
                        pass

        elif (method == "a_star"):
            if (self.astar.shortest_path_overlayed == []):
                self.draw_path_on_maze(maze,pathpts_to_display,method)
            else:
                if config.debug and config.debug_pathplanning:
                    cv2.imshow("maze (Found Path) [a_star]", self.astar.shortest_path_overlayed)
                else:
                    try:
                        cv2.destroyWindow("maze (Found Path) [a_star]")
                    except:
                        pass

        # what I did: -----------------------------------------------------

        elif (method == "BFS"):
            if (self.bfs.shortest_path_overlayed == []):
                self.draw_path_on_maze(maze,pathpts_to_display,method)
            else:
                if config.debug and config.debug_pathplanning:
                    cv2.imshow("maze (Found Path) [BFS]", self.bfs.shortest_path_overlayed)
                else:
                    try:
                        cv2.destroyWindow("maze (Found Path) [BFS]")
                    except:
                        pass
        
        elif (method == "GBFS"):
            if (self.gbfs.shortest_path_overlayed == []):
                self.draw_path_on_maze(maze,pathpts_to_display,method)
            else:
                if config.debug and config.debug_pathplanning:
                    cv2.imshow("maze (Found Path) [GBFS]", self.gbfs.shortest_path_overlayed)
                else:
                    try:
                        cv2.destroyWindow("maze (Found Path) [GBFS]")
                    except:
                        pass


        elif (method == "Bidirectional"):
            if (self.bds.shortest_path_overlayed == []):
                self.draw_path_on_maze(maze,pathpts_to_display,method)
            else:
                if config.debug and config.debug_pathplanning:
                    cv2.imshow("maze (Found Path) [Bidirectional]", self.bds.shortest_path_overlayed)
                else:
                    try:
                        cv2.destroyWindow("maze (Found Path) [Bidirectional]")
                    except:
                        pass


        # ----------------------------------------
        elif (method == "DFS" or method == "DFS_Shortest"):
            self.draw_path_on_maze(maze, pathpts_to_display, method)
        # -----------------------------------

        # -----------------------------------------------------------------

class DFS():

    # A not so simple problem, 
    #    Lets try a recursive approach

    nodes_visited = 0

    @staticmethod
    def get_paths(graph,start,end,path = []):


        # -----------------------------------------------------------------
        DFS.nodes_visited += 1  # ADD THIS LINE
        # -----------------------------------------------------------------
        
        # Update the path to where ever you have been to
        path = path + [start]

        # 2) Define the simplest case
        if (start == end):
            return [path]

        # Handle boundary case [start not part of graph]
        if start not in graph.keys():
            return []
        # List to store all possible paths from start to end
        paths = []

        # 1) Breakdown the complex into simpler subproblems
        for node in graph[start].keys():
            #  Recursively call the problem with simpler case
            # 3) Once encountered base cond >> Roll back answer to solver subproblem
            # Checking if not already traversed and not a "case" key
            if ( (node not in path) and (node!="case") ):
                new_paths = DFS.get_paths(graph,node,end,path)
                for p in new_paths:
                    paths.append(p)

        return paths

    
    # Retrieve all possible paths and their respective costs to reaching the goal node
    @staticmethod
    def get_paths_cost(graph,start,end,path=[],cost=0,trav_cost=0):

        DFS.nodes_visited += 1

        # Update the path and the cost to reaching that path
        path = path + [start]
        cost = cost + trav_cost

        # 2) Define the simplest case
        if start == end:
            return [path],[cost]
        # Handle boundary case [start not part of graph]
        if start not in graph.keys():
            return [],0

        # List to store all possible paths from point A to B
        paths = []
        # List to store costs of each possible path to goal
        costs = []

        # Retrieve all connections for that one damn node you are looking it
        for node in graph[start].keys():

            # Checking if not already traversed and not a "case" key
            if ( (node not in path) and (node!="case") ):

                new_paths,new_costs = DFS.get_paths_cost(graph,node, end,path,cost,graph[start][node]['cost'])

                for p in new_paths:
                    paths.append(p)
                for c in new_costs:
                    costs.append(c)
        
        return paths,costs


# Heap class to be used as a priority queue for dijisktra and A*
class Heap():

    def __init__(self):
        # Priority queue will be stored in an array (list of list containing vertex and their resp distance)
        self.array = []
        # Counter to track nodes left in priority queue
        self.size = 0
        # Curr_pos of each vertex is stored
        self.posOfVertices = []

    # create a minheap node => List(vertex,distance)
    def new_minHeap_node(self,v,dist):
        return([v,dist])

    # Swap node a (List_A) with node b (List_b)
    def swap_nodes(self,a,b):
        temp = self.array[a]
        self.array[a] = self.array[b]
        self.array[b] = temp

    # Convert any part of complete tree in minHeap in O(nlogn) time
    def minHeapify(self,node_idx):
        smallest = node_idx
        left = (node_idx*2)+1
        right = (node_idx*2)+2

        if ((left<self.size) and (self.array[left][1]<self.array[smallest][1])):
            smallest = left
        if ((right<self.size) and (self.array[right][1]<self.array[smallest][1])):
            smallest = right

        # If node_idx is not the smallest
        if(smallest != node_idx):
            # Update the positions to keep smallest on top
            self.posOfVertices[self.array[node_idx][0]] = smallest
            self.posOfVertices[self.array[smallest][0]] = node_idx
            # Swap node_idx with smallest
            self.swap_nodes(node_idx, smallest)
            # Recursively call minHeapify until all subnodes part of minheap or no more subnodes left
            self.minHeapify(smallest)

    # extract top (min value) node from the min-heap => then minheapify to keep heap property
    def extractmin(self):

        # Handling boudary condtion
        if self.size == 0:
            return

        # root node (list[root_vertex,root_value]) extracted
        root = self.array[0]


        # Move Last node to top
        lastNode = self.array[self.size-1]
        self.array[0] = lastNode

        # Update the postion of vertices
        self.posOfVertices[root[0]] = self.size-1
        self.posOfVertices[lastNode[0]] = 0

        # Decrease the size of minheap by 1
        self.size-=1

        # Perform Minheapify from root
        self.minHeapify(0)
        # Return extracted root node to user
        return root

    # Update distance for a node to a new found shorter distance
    def decreaseKey(self,vertx,dist):
        
        # retreviing the idx of vertex we want to decrease value of
        idxofvertex = self.posOfVertices[vertx]

        self.array[idxofvertex][1] = dist

        # Travel up while complete heap is not heapified
        # While idx is valid and (Updated_key_dist < Parent_key_dist)
        while((idxofvertex>0) and (self.array[idxofvertex][1]<self.array[(idxofvertex-1)//2][1])):
            # Update position of parent and curr_node
            self.posOfVertices[self.array[idxofvertex][0]] = (idxofvertex-1)//2 
            self.posOfVertices[self.array[(idxofvertex-1)//2][0]] = idxofvertex

            # Swap curr_node with parent
            self.swap_nodes(idxofvertex, (idxofvertex-1)//2)

            # Navigate to parent and start process again
            idxofvertex = (idxofvertex-1)//2

    # A utility function to check if a given
    # vertex 'v' is in min heap or not
    def isInMinHeap(self, v):
 
        if self.posOfVertices[v] < self.size:
            return True
        return False

class dijisktra():

    def __init__(self):
        
        # State variable 
        self.shortestpath_found = False
        # Once found save the shortest path
        self.shortest_path = []

        self.shortest_path_overlayed = []

        # instance variable assigned obj of heap class for implementing required priority queue
        self.minHeap = Heap()
        
        # Creating dictionaries to manage the world
        self.idxs2vrtxs = {}
        self.vrtxs2idxs = {}
        # Counter added to track total nodes visited to 
        #               reach goal node
        self.dijiktra_nodes_visited = 0

    def ret_shortestroute(self,parent,start,end,route):
        
        # Keep updating the shortest route from end to start by visiting closest vertices starting fron end
        route.append(self.idxs2vrtxs[end])
        
        # Once we have reached the start (maze_entry) => Stop! We found the shortest route
        if (end==start):
            return
        
        # Visit closest vertex to each node
        end = parent[end]
        # Recursively call function with new end point until we reach start
        self.ret_shortestroute(parent, start, end, route)

    def find_best_routes(self,graph,start,end):

        # Teaking the first item of the list created by list comprehension
        # Which is while looping over the key value pair of graph. Return the pairs_idx that match the start key
        start_idx = [idx for idx, key in enumerate(graph.items()) if key[0]==start][0]
        print("Index of search key : {}".format(start_idx))

        # Distanc list storing dist of each node
        dist = []       
        # Storing found shortest subpaths [format ==> (parent_idx = closest_child_idx)]
        parent = []

        # Set size of minHeap to be the total no of keys in the graph.
        self.minHeap.size = len(graph.keys())

        for idx,v in enumerate(graph.keys()):

            # Initialize dist for all vertices to inf
            dist.append(1e7)
            # Creating BinaryHeap by adding one node([vrtx2idx(v),dist]) at a time to minHeap Array
            # So instead of vertex which is a tuple representing an Ip we pass in an index 
            self.minHeap.array.append(self.minHeap.new_minHeap_node(idx, dist[idx]))
            self.minHeap.posOfVertices.append(idx)

            # Initializing parent_nodes_list with -1 for all indices
            parent.append(-1)
            # Updating dictionaries of vertices and their positions
            self.vrtxs2idxs[v] = idx
            self.idxs2vrtxs[idx] = v

        # Set dist of start_idx to 0 while evertything else remains Inf
        dist[start_idx] = 0
        # Decrease Key as new found dist of start_vertex is 0
        self.minHeap.decreaseKey(start_idx, dist[start_idx])

        # Loop as long as Priority Queue has nodes.
        while(self.minHeap.size!=0):
            
            # Counter added for keeping track of nodes visited to reach goal node
            self.dijiktra_nodes_visited += 1

            # Retrieve the node with the min dist (Highest priority)
            curr_top = self.minHeap.extractmin()
            u_idx = curr_top[0]
            u = self.idxs2vrtxs[u_idx]

            # check all neighbors of vertex u and update their distance if found shorter
            for v in graph[u]:
                # Ignore Case node
                if v!= "case":

                    print("Vertex adjacent to {} is {}".format(u,v))
                    v_idx = self.vrtxs2idxs[v]

                    #if we have not found shortest distance to v + new found dist < known dist ==> Update dist for v
                    if ( self.minHeap.isInMinHeap(v_idx) and (dist[u_idx]!=1e7) and
                       (    (graph[u][v]["cost"] + dist[u_idx]) < dist[v_idx] )    ):

                       dist[v_idx] = graph[u][v]["cost"] + dist[u_idx]
                       self.minHeap.decreaseKey(v_idx, dist[v_idx])
                       parent[v_idx] = u_idx
            
            # End Condition: When our End goal has already been visited. 
            #                This means shortest part to end goal has already been found 
            #     Do   --->              Break Loop
            if (u == end):
                break
        
        shortest_path = []
        self.ret_shortestroute(parent, start_idx,self.vrtxs2idxs[end],shortest_path)
        
        # Return route (reversed) to start from the beginned
        self.shortest_path = shortest_path[::-1]
        self.shortestpath_found = True


class a_star(dijisktra):

    def __init__(self):

        super().__init__()
        # Counter added to track total nodes visited to 
        #               reach goal node
        self.astar_nodes_visited = 0

    # Heuristic function ( One of the components required to compute total cost of any node ) 
    @staticmethod
    def euc_d(a,b):
        return sqrt( pow( (a[0]-b[0]),2 ) + pow( (a[1]-b[1]),2 ) )


    # Function Ovverrriding
    def find_best_routes(self,graph,start,end):

        # Teaking the first item of the list created by list comprehension
        # Which is while looping over the key value pair of graph. Return the pairs_idx that match the start key
        start_idx = [idx for idx, key in enumerate(graph.items()) if key[0]==start][0]
        print("Index of search key : {}".format(start_idx))

        # Cost of reaching that node from start
        cost2node = []
        # Distanc list storing dist of each node
        dist = []       
        # Storing found shortest subpaths [format ==> (parent_idx = closest_child_idx)]
        parent = []

        # Set size of minHeap to be the total no of keys in the graph.
        self.minHeap.size = len(graph.keys())

        for idx,v in enumerate(graph.keys()):

            # Initializing the cost 2 node with Infinity
            cost2node.append(1e7)

            # Initialize dist for all vertices to inf
            dist.append(1e7)
            # Creating BinaryHeap by adding one node([vrtx2idx(v),dist]) at a time to minHeap Array
            # So instead of vertex which is a tuple representing an Ip we pass in an index 
            self.minHeap.array.append(self.minHeap.new_minHeap_node(idx, dist[idx]))
            self.minHeap.posOfVertices.append(idx)

            # Initializing parent_nodes_list with -1 for all indices
            parent.append(-1)
            # Updating dictionaries of vertices and their positions
            self.vrtxs2idxs[v] = idx
            self.idxs2vrtxs[idx] = v

        # We set the cost of reaching the start node to 0
        cost2node[start_idx] = 0
        # Total cost(Start Node) = Cost2Node(Start) + Heuristic Cost(Start,End)
        dist[start_idx] = cost2node[start_idx] + self.euc_d(start, end)
        # Decrease Key as new found dist of start_vertex is 0
        self.minHeap.decreaseKey(start_idx, dist[start_idx])

        # Loop as long as Priority Queue has nodes.
        while(self.minHeap.size!=0):
            # Counter added for keeping track of nodes visited to reach goal node
            self.astar_nodes_visited += 1

            # Retrieve the node with the min dist (Highest priority)
            curr_top = self.minHeap.extractmin()
            u_idx = curr_top[0]
            u = self.idxs2vrtxs[u_idx]

            # check all neighbors of vertex u and update their distance if found shorter
            for v in graph[u]:
                # Ignore Case node
                if v!= "case":

                    print("Vertex adjacent to {} is {}".format(u,v))
                    v_idx = self.vrtxs2idxs[v]

                    #if we have not found shortest distance to v + new found cost2Node < known cost2node ==> Update Cost2node for neighbor node
                    if ( self.minHeap.isInMinHeap(v_idx) and (dist[u_idx]!=1e7) and
                       (    (graph[u][v]["cost"] + cost2node[u_idx]) < cost2node[v_idx] )    ):

                       cost2node[v_idx] = graph[u][v]["cost"] + cost2node[u_idx]
                       dist[v_idx] = cost2node[v_idx] + self.euc_d(v, end)
                       self.minHeap.decreaseKey(v_idx, dist[v_idx])
                       parent[v_idx] = u_idx
            
            # End Condition: When our End goal has already been visited. 
            #                This means shortest part to end goal has already been found 
            #     Do   --->              Break Loop
            if (u == end):
                break
        
        shortest_path = []
        self.ret_shortestroute(parent, start_idx,self.vrtxs2idxs[end],shortest_path)
        
        # Return route (reversed) to start from the beginned
        self.shortest_path = shortest_path[::-1]
        self.shortestpath_found = True


class BFS():
    def __init__(self):
        self.shortestpath_found = False
        self.shortest_path = []
        self.shortest_path_overlayed = []
        self.bfs_nodes_visited = 0

    def find_best_routes(self, graph, start, end):
        # 1. Setup our Queue and keep track of where we have been
        queue = [start]
        visited = {start}
        
        # We use a dictionary to remember "who brought us to this square" so we can trace the path back later
        parent = {start: None}

        # 2. While there are still squares to check in our line...
        while len(queue) > 0:
            self.bfs_nodes_visited += 1
            
            # Take the first square from the front of the line
            curr = queue.pop(0)

            # If we found the exit, stop searching!
            if curr == end:
                break

            # 3. Check all neighbors of our current square
            for neighbor in graph[curr]:
                # Ignore the weird "case" key the author uses, and only check unvisited squares
                if neighbor != "case" and neighbor not in visited:
                    visited.add(neighbor)
                    parent[neighbor] = curr
                    queue.append(neighbor) # Add neighbor to the back of the line

        # 4. We found the exit! Now trace our steps backward using the parent dictionary
        curr = end
        path = []
        while curr is not None:
            path.append(curr)
            curr = parent.get(curr)
        
        # Reverse the path so it goes from Start -> End
        self.shortest_path = path[::-1]
        self.shortestpath_found = True

class GBFS():
    def __init__(self):
        self.shortestpath_found = False
        self.shortest_path = []
        self.shortest_path_overlayed = []
        self.gbfs_nodes_visited = 0

    # The Heuristic: Calculates straight-line (Euclidean) distance between two points
    @staticmethod
    def euc_d(a, b):
        from numpy import sqrt
        return sqrt( pow((a[0]-b[0]), 2) + pow((a[1]-b[1]), 2) )

    def find_best_routes(self, graph, start, end):
        # The queue now stores a tuple: (distance_to_exit, node_coordinates)
        queue = [(self.euc_d(start, end), start)]
        visited = {start}
        parent = {start: None}

        while len(queue) > 0:
            self.gbfs_nodes_visited += 1
            
            # Sort the queue so the node with the SMALLEST distance to the exit is always first
            queue.sort(key=lambda x: x[0])
            
            # Take the closest node from the front of the line
            curr_dist, curr = queue.pop(0)

            if curr == end:
                break

            for neighbor in graph[curr]:
                if neighbor != "case" and neighbor not in visited:
                    visited.add(neighbor)
                    parent[neighbor] = curr
                    
                    # Calculate how close this neighbor is to the exit, and add it to the queue
                    h_dist = self.euc_d(neighbor, end)
                    queue.append((h_dist, neighbor))

        curr = end
        path = []
        while curr is not None:
            path.append(curr)
            curr = parent.get(curr)
        
        self.shortest_path = path[::-1]
        self.shortestpath_found = True

class BidirectionalSearch():
    def __init__(self):
        self.shortestpath_found = False
        self.shortest_path = []
        self.shortest_path_overlayed = []
        self.bds_nodes_visited = 0

    def find_best_routes(self, graph, start, end):
        # We need TWO queues and TWO visited lists now (Forward and Backward)
        f_queue = [start]
        b_queue = [end]

        f_visited = {start}
        b_visited = {end}

        # Dictionaries to trace the paths back
        f_parent = {start: None}
        b_parent = {end: None}

        intersect_node = None

        while len(f_queue) > 0 and len(b_queue) > 0:
            
            # --- FORWARD SEARCH STEP ---
            curr_f = f_queue.pop(0)
            self.bds_nodes_visited += 1

            for neighbor in graph[curr_f]:
                if neighbor != "case" and neighbor not in f_visited:
                    f_visited.add(neighbor)
                    f_parent[neighbor] = curr_f
                    f_queue.append(neighbor)
                    
                    # Did we just crash into the backward search puddle?
                    if neighbor in b_visited:
                        intersect_node = neighbor
                        break
            
            if intersect_node:
                break

            # --- BACKWARD SEARCH STEP ---
            curr_b = b_queue.pop(0)
            self.bds_nodes_visited += 1

            for neighbor in graph[curr_b]:
                if neighbor != "case" and neighbor not in b_visited:
                    b_visited.add(neighbor)
                    b_parent[neighbor] = curr_b
                    b_queue.append(neighbor)
                    
                    # Did we just crash into the forward search puddle?
                    if neighbor in f_visited:
                        intersect_node = neighbor
                        break
            
            if intersect_node:
                break

        # --- STITCH THE PATHS TOGETHER ---
        if intersect_node:
            # 1. Trace from Intersect back to Start
            path_f = []
            curr = intersect_node
            while curr is not None:
                path_f.append(curr)
                curr = f_parent.get(curr)
            path_f = path_f[::-1] # Reverse so it goes Start -> Intersect

            # 2. Trace from Intersect back to End
            path_b = []
            curr = b_parent.get(intersect_node)
            while curr is not None:
                path_b.append(curr)
                curr = b_parent.get(curr)
            # No need to reverse this half, it naturally goes Intersect -> End

            # Combine them!
            self.shortest_path = path_f + path_b
            self.shortestpath_found = True