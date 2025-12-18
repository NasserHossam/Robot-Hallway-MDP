import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle, FancyBboxPatch
import time

class RobotMDP:
    """
    MDP for a robot navigating a 1D hallway to reach a charging station.
    
    States: [0, 1, 2, 3]
    Actions: LEFT (0), RIGHT (1)
    Goal: Reach position 3 (charging station)
    """
    
    def __init__(self, discount_factor=0.95):
        # MDP Parameters
        self.states = [0, 1, 2, 3]
        self.n_states = len(self.states)
        self.actions = ['LEFT', 'RIGHT']
        self.n_actions = len(self.actions)
        self.discount = discount_factor
        self.terminal_state = 3
        
        # Transition probabilities
        self.success_prob = 0.8  # Probability of moving in intended direction
        self.stay_prob = 0.2     # Probability of staying in place
        
        # Initialize value function and policy
        self.values = np.zeros(self.n_states)
        self.policy = np.zeros(self.n_states, dtype=int)
        
    def get_next_states(self, state, action):
        """
        Returns list of (next_state, probability) tuples for a given state-action pair.
        """
        if state == self.terminal_state:
            return [(state, 1.0)]  # Terminal state stays terminal
        
        transitions = []
        
        if action == 0:  # LEFT
            if state == 0:
                # At left boundary, can only stay
                transitions.append((0, 1.0))
            else:
                # Move left with success_prob, stay with stay_prob
                transitions.append((state - 1, self.success_prob))
                transitions.append((state, self.stay_prob))
        
        elif action == 1:  # RIGHT
            if state == 3:
                # At right boundary (terminal), stay
                transitions.append((3, 1.0))
            else:
                # Move right with success_prob, stay with stay_prob
                transitions.append((state + 1, self.success_prob))
                transitions.append((state, self.stay_prob))
        
        return transitions
    
    def get_reward(self, state, action, next_state):
        """
        Returns the reward for transitioning from state to next_state via action.
        """
        # Reaching charging station (state 3) gives +10
        if next_state == self.terminal_state and state != self.terminal_state:
            return 10.0
        
        # Every move costs -1 (including staying in non-terminal state)
        return -1.0
    
    def value_iteration(self, theta=0.0001, max_iterations=1000):
        """
        Performs value iteration to find optimal policy.
        
        Args:
            theta: Convergence threshold
            max_iterations: Maximum number of iterations
        """
        print("=" * 60)
        print("RUNNING VALUE ITERATION")
        print("=" * 60)
        
        for iteration in range(max_iterations):
            delta = 0
            old_values = self.values.copy()
            
            # Update value for each state
            for state in self.states:
                if state == self.terminal_state:
                    self.values[state] = 0  # Terminal state has value 0
                    continue
                
                # Calculate value for each action
                action_values = []
                for action in range(self.n_actions):
                    value = 0
                    transitions = self.get_next_states(state, action)
                    
                    for next_state, prob in transitions:
                        reward = self.get_reward(state, action, next_state)
                        value += prob * (reward + self.discount * old_values[next_state])
                    
                    action_values.append(value)
                
                # Take maximum value over actions
                self.values[state] = max(action_values)
                delta = max(delta, abs(self.values[state] - old_values[state]))
            
            if (iteration + 1) % 10 == 0:
                print(f"Iteration {iteration + 1}: Max value change = {delta:.6f}")
            
            # Check for convergence
            if delta < theta:
                print(f"\nConverged after {iteration + 1} iterations!")
                break
        
        # Extract optimal policy
        self._extract_policy()
        
    def _extract_policy(self):
        """
        Extracts the optimal policy from the value function.
        """
        for state in self.states:
            if state == self.terminal_state:
                self.policy[state] = 1  # Arbitrary (terminal state)
                continue
            
            action_values = []
            for action in range(self.n_actions):
                value = 0
                transitions = self.get_next_states(state, action)
                
                for next_state, prob in transitions:
                    reward = self.get_reward(state, action, next_state)
                    value += prob * (reward + self.discount * self.values[next_state])
                
                action_values.append(value)
            
            # Choose action with highest value
            self.policy[state] = np.argmax(action_values)
    
    def print_results(self):
        """
        Prints the optimal policy and value function with Q-values for both actions.
        """
        print("\n" + "=" * 60)
        print("OPTIMAL POLICY AND VALUE FUNCTION")
        print("=" * 60)
        print(f"{'State':<10}{'Optimal Action':<18}{'State Value':<15}{'Q(LEFT)':<15}{'Q(RIGHT)':<15}")
        print("-" * 90)
        for state in self.states:
            if state == self.terminal_state:
                action_name = "TERMINAL"
                print(f"{state:<10}{action_name:<18}{self.values[state]:<15.4f}{'N/A':<15}{'N/A':<15}")
            else:
                action_name = self.actions[self.policy[state]]
                
                # Calculate Q-values for both actions
                q_values = []
                for action in range(self.n_actions):
                    q_value = 0
                    transitions = self.get_next_states(state, action)
                    for next_state, prob in transitions:
                        reward = self.get_reward(state, action, next_state)
                        q_value += prob * (reward + self.discount * self.values[next_state])
                    q_values.append(q_value)
                
                print(f"{state:<10}{action_name:<18}{self.values[state]:<15.4f}{q_values[0]:<15.4f}{q_values[1]:<15.4f}")
        print("=" * 90)
        print("\nNote: Q(LEFT) and Q(RIGHT) show the value of taking each action.")
        print("The optimal action is the one with the HIGHER Q-value.")
        print("As you can see, RIGHT always has higher value than LEFT!")
    
    def simulate_episode(self, start_state, visualize=True):
        """
        Simulates one episode starting from start_state following optimal policy.
        
        Args:
            start_state: Initial position of robot
            visualize: Whether to create visualization
        
        Returns:
            Tuple of (trajectory, total_reward, steps, actions_taken)
        """
        state = start_state
        trajectory = [state]
        actions_taken = []
        total_reward = 0
        steps = 0
        max_steps = 50  # Safety limit
        
        print(f"\n{'='*60}")
        print(f"SIMULATING EPISODE: Starting from position {start_state}")
        print(f"{'='*60}")
        
        while state != self.terminal_state and steps < max_steps:
            action = self.policy[state]
            action_name = self.actions[action]
            actions_taken.append(action_name)
            
            # Sample next state based on transition probabilities
            transitions = self.get_next_states(state, action)
            next_states = [t[0] for t in transitions]
            probs = [t[1] for t in transitions]
            next_state = np.random.choice(next_states, p=probs)
            
            reward = self.get_reward(state, action, next_state)
            
            print(f"Step {steps + 1}: State {state} -> Action {action_name} -> State {next_state} (Reward: {reward:.1f})")
            
            trajectory.append(next_state)
            total_reward += reward
            state = next_state
            steps += 1
        
        print(f"\nEpisode finished!")
        print(f"Total steps: {steps}")
        print(f"Total reward: {total_reward:.2f}")
        print(f"Trajectory: {' -> '.join(map(str, trajectory))}")
        print(f"Actions: {' -> '.join(actions_taken)}")
        print("=" * 60)
        
        if visualize:
            self.visualize_trajectory(trajectory, start_state, actions_taken)
        
        return trajectory, total_reward, steps, actions_taken
    
    def visualize_trajectory(self, trajectory, start_state, actions_taken):
        """
        Creates an animated visualization of the robot's trajectory with actions displayed.
        """
        fig, ax = plt.subplots(figsize=(12, 5))
        
        def update(frame):
            ax.clear()
            ax.set_xlim(-0.5, 3.5)
            ax.set_ylim(-1.2, 1.8)
            ax.set_aspect('equal')
            ax.axis('off')
            ax.set_title(f'Robot 1D Hallway Navigation - Step {frame}/{len(trajectory)-1}', 
                        fontsize=16, fontweight='bold')
            
            # Draw hallway positions
            for pos in self.states:
                if pos == 3:
                    # Charging station (terminal state) - green
                    box = FancyBboxPatch((pos - 0.4, 0.1), 0.8, 0.8,
                                        boxstyle="round,pad=0.05",
                                        facecolor='lightgreen',
                                        edgecolor='darkgreen',
                                        linewidth=3)
                    ax.add_patch(box)
                    ax.text(pos, 0.5, '⚡', ha='center', va='center', fontsize=40)
                    ax.text(pos, -0.3, 'Charging\nStation', ha='center', va='top', 
                           fontsize=10, fontweight='bold')
                else:
                    # Regular position
                    box = FancyBboxPatch((pos - 0.4, 0.1), 0.8, 0.8,
                                        boxstyle="round,pad=0.05",
                                        facecolor='lightblue',
                                        edgecolor='darkblue',
                                        linewidth=2)
                    ax.add_patch(box)
                
                # Position label
                ax.text(pos, 1.2, f'Pos {pos}', ha='center', va='bottom', 
                       fontsize=12, fontweight='bold')
            
            # Draw robot at current position
            current_pos = trajectory[frame]
            robot = plt.Circle((current_pos, 0.5), 0.25, color='red', zorder=10)
            ax.add_patch(robot)
            ax.text(current_pos, 0.5, '🤖', ha='center', va='center', fontsize=30, zorder=11)
            
            # Display current action (if not at terminal state)
            if frame < len(actions_taken):
                action_text = f"Action: {actions_taken[frame]}"
                arrow = "←" if actions_taken[frame] == "LEFT" else "→"
                ax.text(current_pos, 1.5, f"{action_text} {arrow}", 
                       ha='center', va='bottom', fontsize=14, fontweight='bold',
                       bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))
            
            # Draw trajectory path with action labels
            if frame > 0:
                for i in range(frame):
                    # Draw arrow for movement
                    ax.annotate('', xy=(trajectory[i+1], 0.5), xytext=(trajectory[i], 0.5),
                              arrowprops=dict(arrowstyle='->', lw=2, color='orange', alpha=0.6))
                    
                    # Label the arrow with the action taken
                    mid_x = (trajectory[i] + trajectory[i+1]) / 2
                    if i < len(actions_taken):
                        action_label = "L" if actions_taken[i] == "LEFT" else "R"
                        ax.text(mid_x, 0.05, action_label, ha='center', va='top',
                               fontsize=10, color='red', fontweight='bold')
            
            # Info box
            current_action = actions_taken[frame] if frame < len(actions_taken) else "GOAL!"
            info_text = f"Start: Pos {start_state}\nCurrent: Pos {current_pos}\nStep: {frame}\nAction: {current_action}"
            ax.text(1.5, -0.9, info_text, ha='center', va='top', fontsize=11,
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            
            # Display optimal policy below
            policy_text = "Optimal Policy: "
            for s in range(3):
                policy_text += f"State {s}→{self.actions[self.policy[s]]} | "
            ax.text(1.5, -1.5, policy_text[:-3], ha='center', va='top', fontsize=9,
                   style='italic', bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.7))
        
        anim = animation.FuncAnimation(fig, update, frames=len(trajectory),
                                      interval=800, repeat=True)
        plt.tight_layout()
        plt.show()
    
    def test_all_starting_positions(self):
        """
        Tests the optimal policy from all non-terminal starting positions.
        """
        print("\n" + "=" * 60)
        print("TESTING ALL STARTING POSITIONS")
        print("=" * 60)
        
        results = []
        for start_state in [0, 1, 2]:
            print(f"\n--- Testing from position {start_state} ---")
            trajectory, total_reward, steps, actions = self.simulate_episode(start_state, visualize=False)
            results.append({
                'start': start_state,
                'steps': steps,
                'reward': total_reward,
                'trajectory': trajectory,
                'actions': actions
            })
        
        # Summary
        print("\n" + "=" * 60)
        print("SUMMARY OF ALL TESTS")
        print("=" * 60)
        print(f"{'Start Position':<20}{'Steps':<15}{'Total Reward':<20}{'Actions Taken':<30}")
        print("-" * 90)
        for r in results:
            actions_str = ' -> '.join(r['actions'])
            print(f"{r['start']:<20}{r['steps']:<15}{r['reward']:<20.2f}{actions_str:<30}")
        print("=" * 90)
        
        return results


def main():
    """
    Main function to run the MDP solver and simulations.
    """
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 10 + "ROBOT 1D HALLWAY MDP SOLVER" + " " * 20 + "║")
    print("╚" + "=" * 58 + "╝")
    
    # Create MDP with discount factor 0.95
    print("\nInitializing MDP...")
    print("- States: [0, 1, 2, 3]")
    print("- Actions: [LEFT, RIGHT]")
    print("- Success probability: 80%")
    print("- Stay probability: 20%")
    print("- Discount factor: 0.95")
    print("- Terminal state: 3 (Charging Station)")
    
    mdp = RobotMDP(discount_factor=0.95)
    
    # Solve using Value Iteration
    mdp.value_iteration()
    
    # Print results
    mdp.print_results()
    
    # Test from all starting positions
    mdp.test_all_starting_positions()
    
    # Run interactive simulation with visualization
    print("\n" + "=" * 60)
    print("INTERACTIVE SIMULATION WITH VISUALIZATION")
    print("=" * 60)
    
    while True:
        try:
            start = input("\nEnter starting position (0, 1, or 2) or 'q' to quit: ").strip()
            if start.lower() == 'q':
                break
            
            start = int(start)
            if start not in [0, 1, 2]:
                print("Please enter 0, 1, or 2")
                continue
            
            mdp.simulate_episode(start, visualize=True)
            
        except ValueError:
            print("Invalid input. Please enter a number or 'q'")
        except KeyboardInterrupt:
            break
    
    print("\nThank you for using the Robot MDP Solver!")


if __name__ == "__main__":
    main()