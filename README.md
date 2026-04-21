# ROS2 Maze Solving & Path Planning Benchmark

A comprehensive ROS2 and Gazebo-based robotics project focusing on autonomous maze navigation using Computer Vision and advanced pathfinding algorithms. This repository includes the implementation and benchmarking of 7 different pathfinding algorithms: **DFS, DFS Shortest, Dijkstra, A*, BFS, Greedy Best-First Search (GBFS), and Bidirectional Search**.

## ⛲ Features
- **Computer Vision Mapping:** Top-down camera feed is processed via OpenCV to dynamically generate an occupancy grid.
- **7 Pathfinding Algorithms:** From basic uninformed search (BFS, DFS) to informed heuristic search (A*, GBFS) and advanced bidirectional techniques.
- **Automated Benchmarking System:** Evaluates execution time, memory usage, and node expansion for all algorithms.
- **Differential Drive Navigation:** A go-to-goal motion planner handles physical robot movement and orientation.
- **Docker Support:** Fully containerized for easy setup across Windows and Linux.

## 📊 Benchmark Results

| Algorithm | Time (ms) | Peak Mem (KB) | Nodes Expanded | Path Length |
|-----------|-----------|---------------|----------------|-------------|
| DFS | 330.43 | 157.79 | 16,916 | 86 |
| DFS_Shortest | 303.30 | 223.32 | 16,916 | 78 |
| Dijkstra | 12.66 | 26.34 | 159 | 78 |
| A-Star | 18.01 | 30.61 | 115 | 78 |
| BFS | 0.52 | 15.21 | 159 | 78 |
| GBFS | 1.52 | 12.82 | 78 | 78 |
| Bidirectional | 0.49 | 10.27 | 133 | 78 |

![alt text](path_planning_ws/src/maze_bot/maze_bot/path_planned.png)
         
---

## ⚡ Setup & Installation

### Option 1: Docker on Windows/Linux (Highly Recommended)
Docker prevents ROS2 version conflicts and environment issues.

1. **Pull and Start the Container:**
   Make sure Docker Desktop is running, then run:
   ```bash
   docker run -it --name r2_pathplanning_container haiderabbasi333/ros2-pathplanning-course:1 bash
   ```
   *(If you already have the container created, start it via Docker Desktop or `docker start <CONTAINER_ID>`, then enter it via:*
   `docker exec -it $(docker ps -q) bash` *)*

2. **Navigate to the Workspace:**
   ```bash
   cd /root/ROS2-Path-Planning-and-Maze-Solving/path_planning_ws
   ```

3. **Clean and Build:**
   ```bash
   rm -rf build/ install/ log/
   colcon build
   source install/setup.bash
   ```

### Option 2: Native Ubuntu (Linux)
Requires Ubuntu 20.04 and ROS2 Foxy. *(Jazzy/Humble may have Gazebo compatibility issues with older plugins).*

1. **Install Dependencies:**
   ```bash
   sudo apt update
   sudo apt install ros-foxy-gazebo-ros-pkgs python3-opencv
   ```

2. **Source ROS2:**
   ```bash
   source /opt/ros/foxy/setup.bash
   ```
   *(Permanent fix: Add `source /opt/ros/foxy/setup.bash` to your `~/.bashrc` file and reload with `source ~/.bashrc`).*

3. **Build the Workspace:**
   Navigate to `path_planning_ws`, then:
   ```bash
   rm -rf build/ install/ log/
   colcon build
   source install/setup.bash
   ```

---

## 🚀 Running the Simulation

**Step 1: Launch Gazebo and the Robot**
In your terminal (inside the workspace with `source install/setup.bash` executed):
```bash
ros2 launch maze_bot maze_1_robot_camera.launch.py
```
*(If Gazebo fails to launch or a previous instance is stuck, kill it using: `pkill -f gzserver && pkill -f gzclient`)*

**Step 2: Run the Path Planning Node**
Open a new terminal (if using Docker: `docker exec -it $(docker ps -q) bash`), navigate to the workspace, source the setup, and run:
```bash
ros2 run maze_bot maze_solver
```

## 📝 Helpful Docker Commands
- Install nano inside Docker: `apt update && apt install -y nano`
- Copy benchmark files from Docker to your local Windows machine:
  ```bash
  docker cp $(docker ps -q):/root/ROS2-Path-Planning-and-Maze-Solving/path_planning_ws/src/maze_bot/maze_bot/benchmark_results.png /mnt/c/Users/YourName/Desktop/
  ```

## 📝 License
Distributed under the GNU-GPL License.
