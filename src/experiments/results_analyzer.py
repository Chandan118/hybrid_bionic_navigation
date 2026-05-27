"""
Results Analyzer for Hybrid Bionic Navigation
=======================================
Analyzes and visualizes experiment results.
"""

import numpy as np
import json
import os
from typing import Dict, Any, List, Optional
import matplotlib.pyplot as plt
from datetime import datetime


class ResultsAnalyzer:
    """
    Analyzes experiment results and generates reports.
    """
    
    def __init__(self, data_dir: str = "/home/jetson/hybrid_bionic_navigation/data"):
        self.data_dir = data_dir
    
    def load_results(self, session_dir: str) -> Dict[str, Any]:
        """Load results from a session directory."""
        results = {}
        
        # Load metadata
        metadata_path = os.path.join(session_dir, 'metadata.json')
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                results['metadata'] = json.load(f)
        
        # Load experiment summary
        summary_path = os.path.join(session_dir, 'experiment_summary.json')
        if os.path.exists(summary_path):
            with open(summary_path, 'r') as f:
                results['summary'] = json.load(f)
        
        # Load configuration
        config_path = os.path.join(session_dir, 'config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                results['config'] = json.load(f)
        
        return results
    
    def analyze_trajectory(self, trajectory: np.ndarray) -> Dict[str, float]:
        """
        Analyze trajectory quality.
        
        Args:
            trajectory: Array of (x, y, theta) poses
        
        Returns:
            Dictionary of metrics
        """
        if len(trajectory) < 2:
            return {}
        
        # Calculate metrics
        total_distance = 0.0
        max_deviation = 0.0
        straightness = 0.0
        
        for i in range(1, len(trajectory)):
            dx = trajectory[i, 0] - trajectory[i-1, 0]
            dy = trajectory[i, 1] - trajectory[i-1, 1]
            step_distance = np.sqrt(dx**2 + dy**2)
            total_distance += step_distance
        
        # Calculate straightness (ratio of direct distance to path length)
        if total_distance > 0:
            direct_distance = np.sqrt(
                (trajectory[-1, 0] - trajectory[0, 0])**2 +
                (trajectory[-1, 1] - trajectory[0, 1])**2
            )
            straightness = direct_distance / total_distance
        
        # Calculate maximum deviation from straight line
        start = trajectory[0]
        end = trajectory[-1]
        
        for point in trajectory:
            # Distance from point to line between start and end
            dx = end[0] - start[0]
            dy = end[1] - start[1]
            
            if abs(dx) < 1e-6 and abs(dy) < 1e-6:
                deviation = np.sqrt((point[0] - start[0])**2 + (point[1] - start[1])**2)
            else:
                t = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / (dx**2 + dy**2)
                t = np.clip(t, 0, 1)
                
                closest_x = start[0] + t * dx
                closest_y = start[1] + t * dy
                
                deviation = np.sqrt((point[0] - closest_x)**2 + (point[1] - closest_y)**2)
            
            max_deviation = max(max_deviation, deviation)
        
        return {
            'total_distance': total_distance,
            'direct_distance': np.sqrt(
                (trajectory[-1, 0] - trajectory[0, 0])**2 +
                (trajectory[-1, 1] - trajectory[0, 1])**2
            ),
            'straightness': straightness,
            'max_deviation': max_deviation,
            'path_length': len(trajectory)
        }
    
    def compare_methods(self,
                      method_a_results: Dict,
                      method_b_results: Dict) -> Dict[str, Any]:
        """
        Compare results from two navigation methods.
        
        Args:
            method_a_results: Results from method A
            method_b_results: Results from method B
        
        Returns:
            Comparison statistics
        """
        comparison = {}
        
        for key in method_a_results:
            if isinstance(method_a_results[key], (int, float)):
                diff = method_a_results[key] - method_b_results.get(key, 0)
                percent_diff = (diff / max(method_b_results.get(key), 1e-6)) * 100
                
                comparison[key] = {
                    'method_a': method_a_results[key],
                    'method_b': method_b_results.get(key, 0),
                    'difference': diff,
                    'percent_improvement': -percent_diff  # Negative = method A is better
                }
        
        return comparison
    
    def generate_report(self, 
                       results: Dict[str, Any],
                       output_dir: str) -> str:
        """
        Generate comprehensive experiment report.
        
        Args:
            results: Experiment results
            output_dir: Directory to save report
        
        Returns:
            Path to generated report
        """
        os.makedirs(output_dir, exist_ok=True)
        
        report_lines = []
        report_lines.append("=" * 60)
        report_lines.append("HYBRID BIONIC NAVIGATION - EXPERIMENT REPORT")
        report_lines.append("=" * 60)
        report_lines.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Summary statistics
        if 'summary' in results:
            summary = results['summary']
            report_lines.append("\n" + "=" * 60)
            report_lines.append("EXPERIMENT SUMMARY")
            report_lines.append("=" * 60)
            report_lines.append(f"Experiment: {summary.get('experiment_name', 'N/A')}")
            report_lines.append(f"Total trials: {summary.get('total_trials', 0)}")
            report_lines.append(f"Successful: {summary.get('successful_trials', 0)}")
            report_lines.append(f"Failed: {summary.get('failed_trials', 0)}")
            report_lines.append(f"Total duration: {summary.get('total_duration', 0):.2f}s")
        
        # Individual trial results
        if 'summary' in results and 'trial_results' in results['summary']:
            report_lines.append("\n" + "=" * 60)
            report_lines.append("TRIAL DETAILS")
            report_lines.append("=" * 60)
            
            for trial in results['summary']['trial_results']:
                report_lines.append(f"\nTrial {trial['trial_number']}:")
                report_lines.append(f"  Description: {trial.get('description', 'N/A')}")
                report_lines.append(f"  Duration: {trial.get('duration', 0):.2f}s")
                report_lines.append(f"  Success: {trial.get('success', False)}")
                
                if 'metrics' in trial:
                    report_lines.append("  Metrics:")
                    for name, value in trial['metrics'].items():
                        report_lines.append(f"    {name}: {value:.4f}")
        
        # Data collection info
        if 'metadata' in results:
            metadata = results['metadata']
            report_lines.append("\n" + "=" * 60)
            report_lines.append("DATA COLLECTION")
            report_lines.append("=" * 60)
            report_lines.append(f"Total frames: {metadata.get('total_frames', 0)}")
            report_lines.append(f"Duration: {metadata.get('duration', 0):.2f}s")
        
        report_text = "\n".join(report_lines)
        
        # Save report
        report_path = os.path.join(output_dir, 'experiment_report.txt')
        with open(report_path, 'w') as f:
            f.write(report_text)
        
        print(f"Report saved to {report_path}")
        
        return report_path
    
    def plot_trajectory(self, 
                       trajectory: np.ndarray,
                       save_path: Optional[str] = None):
        """Plot trajectory visualization."""
        if len(trajectory) < 2:
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # 2D trajectory
        ax = axes[0]
        ax.plot(trajectory[:, 0], trajectory[:, 1], 'b-', linewidth=2, label='Trajectory')
        ax.plot(trajectory[0, 0], trajectory[0, 1], 'go', markersize=10, label='Start')
        ax.plot(trajectory[-1, 0], trajectory[-1, 1], 'r*', markersize=15, label='End')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title('2D Trajectory')
        ax.legend()
        ax.grid(True)
        ax.axis('equal')
        
        # Heading over time
        ax = axes[1]
        heading_deg = np.rad2deg(trajectory[:, 2])
        ax.plot(heading_deg, 'g-', linewidth=2)
        ax.set_xlabel('Step')
        ax.set_ylabel('Heading (deg)')
        ax.set_title('Heading Over Time')
        ax.grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            print(f"Trajectory plot saved to {save_path}")
        else:
            plt.show()
    
    def plot_comparison(self,
                       results_a: Dict[str, float],
                       results_b: Dict[str, float],
                       labels: List[str] = None,
                       save_path: Optional[str] = None):
        """Plot comparison between two methods."""
        if labels is None:
            labels = ['Method A', 'Method B']
        
        metrics = list(results_a.keys())
        values_a = [results_a[m] for m in metrics]
        values_b = [results_b.get(m, 0) for m in metrics]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.bar(x - width/2, values_a, width, label=labels[0])
        ax.bar(x + width/2, values_b, width, label=labels[1])
        
        ax.set_xlabel('Metric')
        ax.set_ylabel('Value')
        ax.set_title('Method Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.legend()
        ax.grid(True, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            print(f"Comparison plot saved to {save_path}")
        else:
            plt.show()
    
    def create_summary_table(self, 
                           results: Dict[str, Dict[str, float]]) -> str:
        """Create ASCII summary table of results."""
        lines = []
        
        # Header
        lines.append("=" * 80)
        lines.append("EXPERIMENT RESULTS SUMMARY")
        lines.append("=" * 80)
        
        # Column headers
        experiments = list(results.keys())
        metrics = set()
        for exp in experiments:
            metrics.update(results[exp].keys())
        
        metrics = sorted(list(metrics))
        
        # Table header
        header = f"{'Experiment':<25}"
        for metric in metrics:
            header += f"{metric:>15}"
        lines.append(header)
        lines.append("-" * 80)
        
        # Table rows
        for exp in experiments:
            row = f"{exp:<25}"
            for metric in metrics:
                value = results[exp].get(metric, float('nan'))
                if np.isnan(value):
                    row += f"{'N/A':>15}"
                else:
                    row += f"{value:>15.4f}"
            lines.append(row)
        
        lines.append("=" * 80)
        
        return "\n".join(lines)


def main():
    """Test results analyzer."""
    analyzer = ResultsAnalyzer()
    
    # Create sample results
    results = {
        'straight_line': {
            'mean_error': 0.15,
            'std_error': 0.05,
            'success_rate': 95.0
        },
        'turn_90': {
            'mean_error': 5.2,
            'std_error': 2.1,
            'success_rate': 90.0
        },
        'obstacle_avoidance': {
            'collision_rate': 5.0,
            'success_rate': 95.0
        },
        'loop_closure': {
            'mean_return_error': 0.45,
            'std_return_error': 0.15,
            'success_rate': 85.0
        }
    }
    
    # Print summary table
    table = analyzer.create_summary_table(results)
    print(table)
    
    # Plot comparison
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    
    # Generate comparison plot
    analyzer.plot_comparison(
        results['straight_line'],
        {'mean_error': 0.25, 'std_error': 0.08, 'success_rate': 85.0},
        labels=['Hybrid Bionic', 'Baseline'],
        save_path='/home/jetson/hybrid_bionic_navigation/results/comparison.png'
    )


if __name__ == '__main__':
    main()
