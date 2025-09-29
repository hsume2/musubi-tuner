#!/usr/bin/env python3
"""
Simple Optuna hyperparameter search that works with existing training scripts
Uses subprocess to run actual training with different parameters
"""

import argparse
import subprocess
import sys
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List
import tempfile
import os
import gc

# Import improved cache clearing from clear_cache.py
from clear_cache import clear_system_cache, is_docker_container

import optuna
from optuna.trial import TrialState

# Try to import torch for memory management
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# Try to import tensorboard for log parsing
try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False


def get_memory_usage():
    """Get current memory usage for monitoring"""
    memory_info = {}

    if TORCH_AVAILABLE and torch.cuda.is_available():
        memory_info['gpu_allocated'] = torch.cuda.memory_allocated() / 1024**2  # MB
        memory_info['gpu_reserved'] = torch.cuda.memory_reserved() / 1024**2   # MB
        memory_info['gpu_max_allocated'] = torch.cuda.max_memory_allocated() / 1024**2  # MB
        memory_info['gpu_cached'] = torch.cuda.memory_cached() / 1024**2  # MB

        # Get per-device memory stats
        device_count = torch.cuda.device_count()
        memory_info['gpu_count'] = device_count

        for i in range(device_count):
            memory_info[f'gpu_{i}_allocated'] = torch.cuda.memory_allocated(i) / 1024**2
            memory_info[f'gpu_{i}_reserved'] = torch.cuda.memory_reserved(i) / 1024**2

    # Get CPU memory usage
    try:
        import psutil
        process = psutil.Process()
        memory_info['cpu_rss'] = process.memory_info().rss / 1024**2  # MB
        memory_info['cpu_vms'] = process.memory_info().vms / 1024**2  # MB
        memory_info['cpu_percent'] = process.memory_percent()

        # System memory
        system_memory = psutil.virtual_memory()
        memory_info['system_total'] = system_memory.total / 1024**2  # MB
        memory_info['system_available'] = system_memory.available / 1024**2  # MB
        memory_info['system_percent'] = system_memory.percent

        # Get number of child processes (DataLoader workers)
        try:
            children = process.children(recursive=True)
            memory_info['child_processes'] = len(children)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            memory_info['child_processes'] = 0

    except ImportError:
        pass

    return memory_info


def format_memory_info(memory_info):
    """Format memory info for readable logging"""
    lines = []

    if 'gpu_allocated' in memory_info:
        lines.append(f"    GPU: {memory_info['gpu_allocated']:.1f}MB allocated, {memory_info['gpu_reserved']:.1f}MB reserved")
        if memory_info.get('gpu_cached', 0) > 0:
            lines.append(f"         {memory_info['gpu_cached']:.1f}MB cached")

    if 'cpu_rss' in memory_info:
        lines.append(f"    CPU: {memory_info['cpu_rss']:.1f}MB RSS, {memory_info['cpu_percent']:.1f}% usage")

    if 'system_total' in memory_info:
        lines.append(f"    System: {memory_info['system_percent']:.1f}% used ({memory_info['system_available']:.0f}MB/{memory_info['system_total']:.0f}MB available)")

    if memory_info.get('child_processes', 0) > 0:
        lines.append(f"    Processes: {memory_info['child_processes']} child processes running")

    return '\n'.join(lines)


def _calculate_weighted_loss_score(loss_values: list[float], verbose: bool = True) -> float:
    """
    Calculate a weighted score combining final average, convergence rate, and stability

    Args:
        loss_values: List of loss values (should be in chronological order)
        verbose: Whether to print component scores

    Returns:
        Weighted score (lower is better)
    """
    if not loss_values:
        return 10.0  # High penalty for no data

    if len(loss_values) == 1:
        if verbose:
            print(f"  📊 Single loss value: {loss_values[0]:.6f}")
        return loss_values[0]

    # Component 1: Final steps average (70% weight)
    # Use last 10 values or all available if less than 10
    final_steps = min(10, len(loss_values))
    final_losses = loss_values[-final_steps:]
    final_avg = sum(final_losses) / len(final_losses)

    # Component 2: Convergence rate (20% weight)
    # Measure slope of loss decrease (negative slope is good)
    if len(loss_values) >= 3:
        # Simple linear trend over available data
        x_vals = list(range(len(loss_values)))
        y_vals = loss_values

        # Calculate slope using least squares
        n = len(x_vals)
        sum_x = sum(x_vals)
        sum_y = sum(y_vals)
        sum_xy = sum(x * y for x, y in zip(x_vals, y_vals))
        sum_x2 = sum(x * x for x in x_vals)

        # Slope formula: (n*sum_xy - sum_x*sum_y) / (n*sum_x2 - sum_x^2)
        denominator = n * sum_x2 - sum_x * sum_x
        if abs(denominator) > 1e-10:
            slope = (n * sum_xy - sum_x * sum_y) / denominator
        else:
            slope = 0.0

        # Convert to penalty: positive slope (increasing loss) is bad
        # Scale by final_avg to make it proportional
        convergence_penalty = max(0, slope * final_avg * 10)  # Amplify penalty for increasing loss
    else:
        convergence_penalty = 0.0

    # Component 3: Stability (10% weight)
    # Variance in final steps (lower variance is better)
    if len(final_losses) >= 2:
        mean_final = sum(final_losses) / len(final_losses)
        variance = sum((x - mean_final) ** 2 for x in final_losses) / len(final_losses)
        stability_penalty = variance
    else:
        stability_penalty = 0.0

    # Weighted combination
    weighted_score = (0.7 * final_avg +
                     0.2 * convergence_penalty +
                     0.1 * stability_penalty)

    if verbose:
        print(f"  📊 Loss scoring breakdown:")
        print(f"    Final avg ({final_steps} steps): {final_avg:.6f} (weight: 0.7)")
        print(f"    Convergence penalty: {convergence_penalty:.6f} (weight: 0.2)")
        print(f"    Stability penalty: {stability_penalty:.6f} (weight: 0.1)")
        print(f"    Weighted score: {weighted_score:.6f}")

    return weighted_score


def deep_cleanup():
    """Comprehensive memory and cache cleanup"""
    print("🧹 Starting deep cleanup...")

    # Get memory usage before cleanup
    mem_before = get_memory_usage()

    if TORCH_AVAILABLE and torch.cuda.is_available():
        print("  🔧 GPU cleanup...")

        # Synchronize all CUDA operations
        torch.cuda.synchronize()

        # Clear CUDA cache multiple times (sometimes needed)
        for i in range(3):
            torch.cuda.empty_cache()
            time.sleep(0.1)  # Small delay

        # Reset memory stats
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.reset_accumulated_memory_stats()

        # Force garbage collection multiple times
        for i in range(3):
            gc.collect()
            time.sleep(0.1)

        # Try to clear PyTorch's internal caches
        try:
            torch.cuda.ipc_collect()
        except:
            pass

        print(f"    GPU memory before: {mem_before.get('gpu_allocated', 0):.1f}MB allocated, {mem_before.get('gpu_reserved', 0):.1f}MB reserved")

    # CPU cleanup
    print("  🔧 CPU cleanup...")

    # Multiple rounds of garbage collection
    for i in range(5):
        gc.collect()
        time.sleep(0.1)

    # Clear Python internal caches
    try:
        import sys
        # Clear module cache entries that can be cleared
        for module_name in list(sys.modules.keys()):
            if hasattr(sys.modules[module_name], '__pycache__'):
                delattr(sys.modules[module_name], '__pycache__')
    except:
        pass

    # Clear OS-level caches
    clear_system_caches()

    # Final memory usage
    mem_after = get_memory_usage()

    if TORCH_AVAILABLE and torch.cuda.is_available():
        print(f"    GPU memory after: {mem_after.get('gpu_allocated', 0):.1f}MB allocated, {mem_after.get('gpu_reserved', 0):.1f}MB reserved")
        gpu_freed = mem_before.get('gpu_allocated', 0) - mem_after.get('gpu_allocated', 0)
        if gpu_freed > 0:
            print(f"    🎉 Freed {gpu_freed:.1f}MB GPU memory")

    cpu_freed = mem_before.get('cpu_rss', 0) - mem_after.get('cpu_rss', 0)
    if cpu_freed > 0:
        print(f"    🎉 Freed {cpu_freed:.1f}MB CPU memory")

    print("✅ Deep cleanup completed")


def clear_gpu_memory():
    """Clear GPU memory cache (legacy function, now calls deep_cleanup)"""
    deep_cleanup()


def clear_dataloader_workers():
    """Kill any lingering DataLoader worker processes"""
    try:
        import psutil
        current_process = psutil.Process()
        children = current_process.children(recursive=True)

        for child in children:
            try:
                # Look for python processes that might be DataLoader workers
                if 'python' in child.name().lower():
                    print(f"  🔧 Terminating potential DataLoader worker: PID {child.pid}")
                    child.terminate()
                    child.wait(timeout=3)
            except (psutil.NoSuchProcess, psutil.TimeoutExpired, psutil.AccessDenied):
                pass
    except ImportError:
        # psutil not available, try a different approach
        try:
            subprocess.run(['pkill', '-f', 'DataLoader'], check=False, capture_output=True)
        except:
            pass


def clear_system_caches():
    """Clear system caches using improved method from clear_cache.py"""
    # Use the improved clear_system_cache function
    clear_system_cache()

    # Clear DataLoader workers
    clear_dataloader_workers()


class SimpleOptunaSearch:
    """Simple Optuna search using subprocess calls to existing training scripts"""

    def __init__(self, base_command: List[str], search_config: Dict[str, Any], aggressive_cleanup: bool = False):
        """
        Initialize search

        Args:
            base_command: Base training command (e.g., ['python', 'wan_train_network.py', ...])
            search_config: Search space configuration
            aggressive_cleanup: Enable aggressive memory cleanup between trials
        """
        self.base_command = base_command
        self.search_config = search_config
        self.aggressive_cleanup = aggressive_cleanup
        self.study_name = f"simple_search_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.output_dir = Path("./output/optuna_searches") / self.study_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Save search configuration
        with open(self.output_dir / "search_config.json", 'w') as f:
            json.dump(search_config, f, indent=2)

    def objective(self, trial: optuna.Trial) -> tuple[float, float]:
        """
        Objective function for Optuna optimization

        Args:
            trial: Optuna trial object

        Returns:
            Objective value (lower is better)
        """
        # Clear memory before starting trial
        print(f"\n🔧 Pre-trial cleanup for Trial {trial.number}")
        mem_before_trial = get_memory_usage()
        if mem_before_trial:
            print(f"📊 Memory before trial:")
            print(format_memory_info(mem_before_trial))

        deep_cleanup()

        # Sample hyperparameters
        params = self._sample_hyperparameters(trial)

        # Create command with sampled parameters
        command = self._build_command(params, trial)

        # Set up trial directory
        trial_dir = self.output_dir / f"trial_{trial.number:04d}"
        trial_dir.mkdir(parents=True, exist_ok=True)

        # Update command with trial-specific paths
        command.extend([
            "--output_dir", str(trial_dir),
            "--output_name", f"trial_{trial.number:04d}",  # Fix checkpoint naming error
            "--logging_dir", str(trial_dir / "logs"),
            "--max_train_steps", str(self.search_config.get('max_steps', 500)),
            "--save_every_n_steps", "99999",  # Don't save checkpoints during search
        ])

        try:
            print(f"\n🔍 Trial {trial.number}: {params}")
            print(f"Command: {' '.join(command)}")

            # Run training with real-time output using unbuffered streams
            start_time = time.time()

            # Use unbuffered output and combine stderr with stdout for real-time capture
            env = os.environ.copy()
            env['PYTHONUNBUFFERED'] = '1'  # Force unbuffered output

            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,  # Redirect stderr to stdout for combined output
                text=True,
                bufsize=0,  # Unbuffered
                env=env
            )

            # Capture output while printing in real-time
            all_output = []

            print(f"🏃 Trial {trial.number} running...")
            last_memory_check = time.time()
            memory_check_interval = 120  # Check memory every 2 minutes

            while True:
                # Check if process has finished
                if process.poll() is not None:
                    break

                # Periodic memory monitoring during training
                current_time = time.time()
                if current_time - last_memory_check > memory_check_interval:
                    mem_info = get_memory_usage()
                    if mem_info and mem_info.get('gpu_allocated', 0) > 0:
                        print(f"[T{trial.number:02d}] 📊 Memory check: GPU {mem_info['gpu_allocated']:.0f}MB, CPU {mem_info['cpu_rss']:.0f}MB")

                        # Warn if GPU memory is getting high (over 90% of reserved)
                        gpu_usage_ratio = mem_info.get('gpu_allocated', 0) / max(mem_info.get('gpu_reserved', 1), 1)
                        if gpu_usage_ratio > 0.9:
                            print(f"[T{trial.number:02d}] ⚠️ High GPU memory usage: {gpu_usage_ratio*100:.1f}%")

                    last_memory_check = current_time

                # Read available output (both stdout and stderr combined)
                if process.stdout and process.stdout.readable():
                    line = process.stdout.readline()
                    if line:
                        all_output.append(line)
                        print(f"[T{trial.number:02d}] {line.rstrip()}")

                # Small sleep to prevent excessive CPU usage
                time.sleep(0.01)  # Reduced sleep for more responsive output

            # Get any remaining output
            remaining_output, _ = process.communicate()
            if remaining_output:
                all_output.extend(remaining_output.splitlines(True))
                for line in remaining_output.splitlines():
                    if line.strip():
                        print(f"[T{trial.number:02d}] {line}")

            end_time = time.time()

            # Reconstruct full output
            full_stdout = ''.join(all_output)
            full_stderr = ""  # All output is now in stdout since we redirected stderr

            if process.returncode != 0:
                print(f"❌ Trial {trial.number} failed with return code {process.returncode}")
                print("OUTPUT:", full_stdout[-500:])  # Last 500 chars

                # Save trial info even on failure
                try:
                    trial_info = {
                        'trial_number': trial.number,
                        'parameters': params,
                        'status': 'failed',
                        'return_code': process.returncode,
                        'duration_seconds': end_time - start_time,
                        'command': ' '.join(command),
                        'output': full_stdout[-2000:],  # Last 2000 chars
                        'timestamp': datetime.now().isoformat()
                    }

                    with open(trial_dir / "trial_info.json", 'w') as f:
                        json.dump(trial_info, f, indent=2)
                    print(f"📝 Saved trial info for failed trial {trial.number}")
                except Exception as save_error:
                    print(f"⚠️ Could not save trial info: {save_error}")

                raise optuna.TrialPruned()

            # Extract final loss from output
            final_loss = self._extract_final_loss(full_stdout, trial_dir)
            validation_loss, average_loss = final_loss

            # Save trial results
            trial_info = {
                'trial_number': trial.number,
                'parameters': params,
                'status': 'completed',
                'final_loss': {
                    'validation_loss': validation_loss,
                    'average_loss': average_loss
                },
                'duration_seconds': end_time - start_time,
                'command': ' '.join(command),
                'output': full_stdout[-2000:],  # Last 2000 chars (combined stdout/stderr)
                'timestamp': datetime.now().isoformat()
            }

            with open(trial_dir / "trial_info.json", 'w') as f:
                json.dump(trial_info, f, indent=2)

            print(f"✅ Trial {trial.number} completed: validation_loss={validation_loss:.6f}, average_loss={average_loss:.6f}, time={end_time-start_time:.1f}s")

            # Clear memory after trial completion
            print(f"🔧 Post-trial cleanup for Trial {trial.number}")
            deep_cleanup()

            # Memory usage after cleanup
            mem_after_trial = get_memory_usage()
            if mem_after_trial:
                print(f"📊 Memory after trial:")
                print(format_memory_info(mem_after_trial))

            if self.aggressive_cleanup:
                print("🔧 Aggressive cleanup enabled - additional system cleanup")
                clear_system_caches()
                # Add brief pause to let system stabilize
                time.sleep(2)

            return final_loss

        except Exception as e:
            print(f"❌ Trial {trial.number} error: {e}")

            # Save trial info even on failure
            try:
                trial_info = {
                    'trial_number': trial.number,
                    'parameters': params,
                    'status': 'failed',
                    'error': str(e),
                    'duration_seconds': time.time() - start_time if 'start_time' in locals() else None,
                    'command': ' '.join(command),
                    'output': all_output[-2000:] if 'all_output' in locals() and all_output else '',
                    'timestamp': datetime.now().isoformat()
                }

                with open(trial_dir / "trial_info.json", 'w') as f:
                    json.dump(trial_info, f, indent=2)
                print(f"📝 Saved trial info for failed trial {trial.number}")
            except Exception as save_error:
                print(f"⚠️ Could not save trial info: {save_error}")

            # Clear memory after error
            print(f"🔧 Cleanup after error for Trial {trial.number}")
            deep_cleanup()
            raise optuna.TrialPruned()

    def _sample_hyperparameters(self, trial: optuna.Trial) -> Dict[str, Any]:
        """Sample hyperparameters from search space"""
        params = {}

        # Learning rate
        if 'learning_rate' in self.search_config:
            config = self.search_config['learning_rate']
            params['learning_rate'] = trial.suggest_float(
                'learning_rate',
                config['min'],
                config['max'],
                log=config.get('log', True)
            )

        # Network dimension
        if 'network_dim' in self.search_config:
            config = self.search_config['network_dim']
            params['network_dim'] = trial.suggest_int(
                'network_dim',
                config['min'],
                config['max'],
                step=config.get('step', 8)
            )

        # Discrete flow shift
        if 'discrete_flow_shift' in self.search_config:
            config = self.search_config['discrete_flow_shift']
            params['discrete_flow_shift'] = trial.suggest_float(
                'discrete_flow_shift',
                config['min'],
                config['max']
            )

        # Categorical parameters
        for param_name in ['timestep_sampling', 'lr_scheduler', 'optimizer_type']:
            if param_name in self.search_config:
                config = self.search_config[param_name]
                params[param_name] = trial.suggest_categorical(
                    param_name,
                    config['choices']
                )

        # Integer parameters
        for param_name in ['gradient_accumulation_steps', 'lr_warmup_steps', 'blocks_to_swap']:
            if param_name in self.search_config:
                config = self.search_config[param_name]
                params[param_name] = trial.suggest_int(
                    param_name,
                    config['min'],
                    config['max'],
                    step=config.get('step', 1)
                )

        # Float parameters (non-log scale)
        for param_name in ['max_grad_norm', 'weight_decay', 'adam_beta1', 'adam_beta2', 'adam_epsilon']:
            if param_name in self.search_config:
                config = self.search_config[param_name]
                params[param_name] = trial.suggest_float(
                    param_name,
                    config['min'],
                    config['max'],
                    log=config.get('log', False)
                )

        # Network alpha (can be independent or tied to network_dim)
        if 'network_alpha' in self.search_config:
            config = self.search_config['network_alpha']
            if isinstance(config, dict):
                # Independent network_alpha
                params['network_alpha'] = trial.suggest_int(
                    'network_alpha',
                    config['min'],
                    config['max'],
                    step=config.get('step', 8)
                )
            elif config == 'same_as_network_dim':
                # Will be handled in _build_command
                pass

        return params

    def _build_command(self, params: Dict[str, Any], trial: optuna.Trial) -> List[str]:
        """Build command with sampled parameters"""
        command = self.base_command.copy()

        # Add parameters to command
        for param_name, value in params.items():
            command.extend([f"--{param_name}", str(value)])

        # Handle network_alpha
        if 'network_alpha' not in params and 'network_dim' in params:
            # If network_alpha wasn't independently sampled, tie it to network_dim
            # Check if config specifies to tie them or if it's just not specified
            alpha_config = self.search_config.get('network_alpha', 'same_as_network_dim')
            if alpha_config == 'same_as_network_dim' or alpha_config is None:
                network_alpha = params['network_dim']
                command.extend(["--network_alpha", str(network_alpha)])

        return command

    def _extract_loss_from_tensorboard(self, logs_dir: Path) -> tuple[float, float]:
        """Extract multi-objective loss from TensorBoard logs: (last validation loss, last average loss)"""
        if not TENSORBOARD_AVAILABLE:
            return None

        try:
            # Find tensorboard event files (search recursively)
            event_files = list(logs_dir.glob("**/events.out.tfevents.*"))
            if not event_files:
                return None

            # Use the most recent event file
            event_file = max(event_files, key=lambda f: f.stat().st_mtime)

            # Load tensorboard data
            ea = EventAccumulator(str(event_file))
            ea.Reload()

            # Extract validation loss
            validation_loss = None
            if 'loss/validation' in ea.Tags()['scalars']:
                scalar_events = ea.Scalars('loss/validation')
                if scalar_events:
                    validation_loss = scalar_events[-1].value  # Last value
                    print(f"✅ Found validation loss: {validation_loss:.6f}")

            # Extract average loss
            average_loss = None
            if 'loss/average' in ea.Tags()['scalars']:
                scalar_events = ea.Scalars('loss/average')
                if scalar_events:
                    average_loss = scalar_events[-1].value  # Last value
                    print(f"✅ Found average loss: {average_loss:.6f}")

            # Ensure we have both required metrics
            if validation_loss is None or average_loss is None:
                print("⚠️ Required loss metrics not found in TensorBoard logs")
                return None

            print(f"✅ TensorBoard multi-objective: validation={validation_loss:.6f}, average={average_loss:.6f}")
            return (validation_loss, average_loss)

        except Exception as e:
            print(f"⚠️ Error reading TensorBoard logs: {e}")
            return None

    def _extract_final_loss(self, stdout: str, trial_dir: Path = None) -> tuple[float, float]:
        """Extract multi-objective final loss from training output or TensorBoard logs"""

        # Try TensorBoard first (more reliable)
        if trial_dir:
            logs_dir = trial_dir / "logs"
            if logs_dir.exists():
                tb_loss = self._extract_loss_from_tensorboard(logs_dir)
                if tb_loss is not None:
                    return tb_loss

        # Error out if TensorBoard not available or no logs found
        raise ValueError("Could not extract loss metrics from TensorBoard logs")

    def run_search(self, n_trials: int = 20, use_dashboard: bool = True):
        """Run hyperparameter search"""
        # Create storage for dashboard (persistent across runs)
        storage_url = f"sqlite:///{self.output_dir.parent}/optuna_studies.db"

        # Create study with persistent storage for multi-objective optimization
        study = optuna.create_study(
            study_name=self.study_name,
            directions=['minimize', 'minimize'],  # Multi-objective: [validation_loss, average_loss]
            storage=storage_url,
            load_if_exists=True,  # Resume if study exists
            sampler=optuna.samplers.TPESampler(
                n_startup_trials=10,
                n_ei_candidates=24
            ),
            pruner=optuna.pruners.HyperbandPruner(
                min_resource=50,
                max_resource=self.search_config.get('max_steps', 500),
                reduction_factor=3
            )
        )

        if use_dashboard:
            print(f"   Run: optuna-dashboard {storage_url}")
            print(f"   Study name: {self.study_name}")

        print(f"🚀 Starting Optuna search: {self.study_name}")
        print(f"📁 Output directory: {self.output_dir}")
        print(f"🔢 Running {n_trials} trials...")
        print(f"⏱️ Max steps per trial: {self.search_config.get('max_steps', 500)}")

        # Initial memory cleanup
        print("🔧 Initial memory cleanup")
        deep_cleanup()
        clear_system_caches()

        # Run optimization
        try:
            study.optimize(self.objective, n_trials=n_trials)
        except KeyboardInterrupt:
            print("\n⏹️ Search interrupted by user")

        # Save results
        self._save_results(study)
        return study

    def _save_results(self, study: optuna.Study):
        """Save search results for multi-objective optimization"""
        # Study summary
        completed_trials = [t for t in study.trials if t.state == TrialState.COMPLETE]

        if not completed_trials:
            print("❌ No trials completed successfully")
            return

        # For multi-objective, get Pareto front trials
        pareto_trials = []
        if completed_trials:
            try:
                # Get trials on the Pareto front
                pareto_trials = study.trials_dataframe()[study.trials_dataframe()['state'] == 'COMPLETE']
                # Optuna doesn't have a direct best_trial for multi-objective, so we'll pick based on first objective
                best_by_validation = min(completed_trials, key=lambda t: t.values[0] if t.values else float('inf'))
            except:
                best_by_validation = None

        summary = {
            'study_name': self.study_name,
            'n_trials': len(study.trials),
            'completed_trials': len(completed_trials),
            'pareto_front_size': len(pareto_trials) if isinstance(pareto_trials, list) else len(pareto_trials.index) if hasattr(pareto_trials, 'index') else 0,
            'best_by_validation': {
                'number': best_by_validation.number,
                'values': best_by_validation.values,
                'params': best_by_validation.params
            } if best_by_validation and best_by_validation.values else None,
            'search_time': datetime.now().isoformat()
        }

        with open(self.output_dir / 'summary.json', 'w') as f:
            json.dump(summary, f, indent=2)

        # Best configuration for reuse (based on validation loss)
        if best_by_validation and best_by_validation.values:
            best_config = best_by_validation.params.copy()
            if 'network_dim' in best_config:
                best_config['network_alpha'] = best_config['network_dim']

            with open(self.output_dir / 'best_config.json', 'w') as f:
                json.dump(best_config, f, indent=2)

        # Generate report (disabled for now)
        # self._generate_report(study)

        # Print results
        print(f"\n🎉 Multi-Objective Search Complete!")
        if best_by_validation and best_by_validation.values:
            print(f"🏆 Best trial (by validation loss): {best_by_validation.number}")
            print(f"📉 Best values: validation={best_by_validation.values[0]:.6f}, average={best_by_validation.values[1]:.6f}")
            print(f"⚙️ Best params: {best_by_validation.params}")
        print(f"📊 Results saved to: {self.output_dir}")

    def _generate_report(self, study: optuna.Study):
        """Generate simple HTML report for multi-objective optimization"""
        html = f"""
<!DOCTYPE html>
<html>
<head><title>Multi-Objective Optuna Search Results</title>
<style>
body {{font-family: Arial, sans-serif; margin: 20px;}}
.best {{background: #e7f5e7; padding: 15px; border: 2px solid #4caf50; margin: 10px 0;}}
.pareto {{background: #fff2e7; padding: 15px; border: 2px solid #ff9800; margin: 10px 0;}}
table {{border-collapse: collapse; width: 100%;}}
th, td {{border: 1px solid #ddd; padding: 8px; text-align: left;}}
th {{background-color: #f2f2f2;}}
</style>
</head>
<body>
<h1>Multi-Objective Hyperparameter Search Results</h1>
<p>Study: {self.study_name}</p>
<p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
<p>Objectives: [validation_loss, average_loss] - both minimized</p>
"""

        # Get best trial by validation loss (first objective)
        completed = [t for t in study.trials if t.state == TrialState.COMPLETE]
        if completed:
            best_by_validation = min(completed, key=lambda t: t.values[0] if t.values else float('inf'))

            if best_by_validation and best_by_validation.values:
                html += f"""
<div class="best">
<h2>Best Configuration (by Validation Loss)</h2>
<p><strong>Trial:</strong> {best_by_validation.number}</p>
<p><strong>Validation Loss:</strong> {best_by_validation.values[0]:.6f}</p>
<p><strong>Average Loss:</strong> {best_by_validation.values[1]:.6f}</p>
<p><strong>Parameters:</strong></p>
<ul>
"""
                for param, value in best_by_validation.params.items():
                    if param == 'learning_rate':
                        html += f"<li>{param}: {value:.2e}</li>"
                    else:
                        html += f"<li>{param}: {value}</li>"

                html += "</ul></div>"

        # All trials table
        if completed:
            html += """
<h2>All Trials (Multi-Objective)</h2>
<table>
<tr><th>Trial</th><th>Validation Loss</th><th>Average Loss</th><th>Learning Rate</th><th>Network Dim</th><th>Other Params</th></tr>
"""
            # Sort by validation loss (first objective)
            for trial in sorted(completed, key=lambda t: t.values[0] if t.values else float('inf')):
                if trial.values:
                    other_params = {k: v for k, v in trial.params.items()
                                  if k not in ['learning_rate', 'network_dim']}
                    lr_display = f"{trial.params['learning_rate']:.2e}" if 'learning_rate' in trial.params else 'N/A'
                    html += f"""
<tr>
<td>{trial.number}</td>
<td>{trial.values[0]:.6f}</td>
<td>{trial.values[1]:.6f}</td>
<td>{lr_display}</td>
<td>{trial.params.get('network_dim', 'N/A')}</td>
<td>{', '.join(f'{k}={v}' for k, v in other_params.items())}</td>
</tr>
"""
            html += "</table>"

        html += """
<h2>Usage</h2>
<p>To use the best configuration (by validation loss), run your training command with these parameters:</p>
<pre>python your_training_script.py \\"""

        if completed and best_by_validation and best_by_validation.values:
            for param, value in best_by_validation.params.items():
                html += f"""
    --{param} {value} \\"""
            if 'network_dim' in best_by_validation.params:
                html += f"""
    --network_alpha {best_by_validation.params['network_dim']} \\"""

        html += """
    [your other arguments]</pre>

<h2>About Multi-Objective Optimization</h2>
<p>This search optimized two objectives simultaneously:</p>
<ul>
<li><strong>Validation Loss:</strong> The final validation loss value (if available)</li>
<li><strong>Average Loss:</strong> The final average training loss value</li>
</ul>
<p>The "best" configuration shown above is the one with the lowest validation loss.
For production use, consider examining the Pareto front of non-dominated solutions.</p>
</body></html>
"""

        with open(self.output_dir / 'report.html', 'w') as f:
            f.write(html)


def main():
    parser = argparse.ArgumentParser(description='Simple Optuna hyperparameter search')
    parser.add_argument('--script', required=True, help='Training script to run (e.g., wan_train_network.py)')
    parser.add_argument('--n_trials', type=int, default=10, help='Number of trials')
    parser.add_argument('--max_steps', type=int, default=500, help='Max steps per trial')
    parser.add_argument('--search_config', help='JSON file with search space')
    parser.add_argument('--no-dashboard', action='store_true', help='Disable dashboard hints')
    parser.add_argument('--aggressive-cleanup', action='store_true', help='Enable aggressive memory cleanup between trials')

    # Parse known args and pass rest to training script
    args, remaining = parser.parse_known_args()

    # Default search configuration
    if args.search_config and Path(args.search_config).exists():
        with open(args.search_config, 'r') as f:
            search_config = json.load(f)
    else:
        search_config = {
            'max_steps': args.max_steps,
            'learning_rate': {'min': 1e-6, 'max': 1e-3, 'log': True},
            'network_dim': {'min': 8, 'max': 64, 'step': 8},
            'discrete_flow_shift': {'min': 1.0, 'max': 5.0},
            'timestep_sampling': {'choices': ['uniform', 'logsnr', 'sigmoid']},
            'lr_scheduler': {'choices': ['cosine', 'linear', 'constant']},
            'optimizer_type': {'choices': ['AdamW8bit', 'AdamW']},
            'gradient_accumulation_steps': {'min': 1, 'max': 4}
        }

    # Build base command
    if args.script.startswith('accelerate'):
        base_command = remaining
    else:
        base_command = [sys.executable, args.script] + remaining

    print("🔧 Base command:", ' '.join(base_command))
    print("🔍 Search config:", search_config)

    # Run search
    search = SimpleOptunaSearch(base_command, search_config, aggressive_cleanup=args.aggressive_cleanup)
    study = search.run_search(n_trials=args.n_trials, use_dashboard=not args.no_dashboard)


if __name__ == '__main__':
    main()