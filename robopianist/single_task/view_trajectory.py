"""
 high_level_trajectories 

Usage:
    python view_trajectory.py                          #  Adieu_0
    python view_trajectory.py --task Adieu_0           # 
    python view_trajectory.py --task Adieu_0 --plot    # 
"""

import argparse
from pathlib import Path

import numpy as np

       
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_trajectory(task_name: str):
    """Load left/right hand trajectory arrays for one task."""
    base_path = PROJECT_ROOT / "dataset/high_level_trajectories"
    
    lh_path = base_path / f"{task_name}_left_hand_action_list.npy"
    rh_path = base_path / f"{task_name}_right_hand_action_list.npy"
    
    if not lh_path.exists():
        raise FileNotFoundError(f": {lh_path}")
    if not rh_path.exists():
        raise FileNotFoundError(f": {rh_path}")
    
    lh_data = np.load(lh_path)
    rh_data = np.load(rh_path)
    
    return lh_data, rh_data


def analyze_trajectory(data: np.ndarray, hand_name: str):
    """Print descriptive stats for one hand trajectory."""
    print(f"\n{'='*60}")
    print(f"{hand_name} ")
    print(f"{'='*60}")
    
    print(f"\n:")
    print(f"  Shape: {data.shape}")
    print(f"  Dtype: {data.dtype}")
    print(f"  : T={data.shape[0]} , {data.shape[1]} , {data.shape[2]} ")
    
    print(f"\n (8 x 6):")
    print(f"   0: x ")
    print(f"   1: y ")
    print(f"   2: z ")
    print(f"   3: qw ( w)")
    print(f"   4: qx ( x)")
    print(f"   5: qy ( y)")
    print(f"   6: qz ( z)")
    print(f"   7: ")
    print(f"  : [wrist, thumb, index, middle, ring, pinky]")
    
    print(f"\n:")
    row_names = ['x', 'y', 'z', 'qw', 'qx', 'qy', 'qz', 'key']
    for i, name in enumerate(row_names):
        row_data = data[:, i, :]
        print(f"  {name:3s}: min={row_data.min():8.4f}, max={row_data.max():8.4f}, "
              f"mean={row_data.mean():8.4f}, std={row_data.std():8.4f}")
    
    print(f"\n:")
    qw = data[:, 3, :]
    qx = data[:, 4, :]
    qy = data[:, 5, :]
    qz = data[:, 6, :]
    is_identity = (
        np.allclose(qw, 1.0) and
        np.allclose(qx, 0.0) and
        np.allclose(qy, 0.0) and
        np.allclose(qz, 0.0)
    )
    print(f"   identity [1,0,0,0]: {is_identity}")
    print(f"  qw unique values: {np.unique(qw)}")
    print(f"  qx unique values: {np.unique(qx)}")
    
    print(f"\n:")
    key_data = data[:, 7, :]
    unique_keys = np.unique(key_data)
    print(f"  Unique values: {unique_keys}")
    print(f"  -1 ")
    
    print(f"\n3:")
    for t in range(min(3, data.shape[0])):
        print(f"\n  t={t}:")
        print(f"    wrist pos:  ({data[t,0,0]:.4f}, {data[t,1,0]:.4f}, {data[t,2,0]:.4f})")
        print(f"    thumb pos:  ({data[t,0,1]:.4f}, {data[t,1,1]:.4f}, {data[t,2,1]:.4f})")
        print(f"    index pos:  ({data[t,0,2]:.4f}, {data[t,1,2]:.4f}, {data[t,2,2]:.4f})")
        print(f"    key pressed: {data[t,7,:]}")


def plot_trajectory(lh_data: np.ndarray, rh_data: np.ndarray, task_name: str):
    """Plot 2D XYZ curves for both hands."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print(" matplotlib: pip install matplotlib")
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f'{task_name} Hand Trajectories', fontsize=14)
    
    T = lh_data.shape[0]
    time = np.arange(T)
    finger_names = ['wrist', 'thumb', 'index', 'middle', 'ring', 'pinky']
    colors = ['black', 'red', 'blue', 'green', 'orange', 'purple']
    
        
    for col_idx in range(6):
        axes[0, 0].plot(time, lh_data[:, 0, col_idx], color=colors[col_idx], 
                        label=finger_names[col_idx], alpha=0.7)
        axes[0, 1].plot(time, lh_data[:, 1, col_idx], color=colors[col_idx], alpha=0.7)
        axes[0, 2].plot(time, lh_data[:, 2, col_idx], color=colors[col_idx], alpha=0.7)
    
    axes[0, 0].set_ylabel('Left Hand')
    axes[0, 0].set_title('X coordinate')
    axes[0, 1].set_title('Y coordinate')
    axes[0, 2].set_title('Z coordinate')
    axes[0, 0].legend(loc='upper right', fontsize=8)
    
        
    for col_idx in range(6):
        axes[1, 0].plot(time, rh_data[:, 0, col_idx], color=colors[col_idx], alpha=0.7)
        axes[1, 1].plot(time, rh_data[:, 1, col_idx], color=colors[col_idx], alpha=0.7)
        axes[1, 2].plot(time, rh_data[:, 2, col_idx], color=colors[col_idx], alpha=0.7)
    
    axes[1, 0].set_ylabel('Right Hand')
    axes[1, 0].set_xlabel('Time step')
    axes[1, 1].set_xlabel('Time step')
    axes[1, 2].set_xlabel('Time step')
    
    for ax in axes.flatten():
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
          
    save_path = PROJECT_ROOT / f"robopianist/single_task/{task_name}_trajectory.png"
    plt.savefig(save_path, dpi=150)
    print(f"\n: {save_path}")
    
    plt.show()


def plot_3d_trajectory(lh_data: np.ndarray, rh_data: np.ndarray, task_name: str):
    """Plot 3D trajectories for both hands."""
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
    except ImportError:
        print(" matplotlib: pip install matplotlib")
        return
    
    fig = plt.figure(figsize=(14, 6))
    
           
    ax1 = fig.add_subplot(121, projection='3d')
    finger_names = ['wrist', 'thumb', 'index', 'middle', 'ring', 'pinky']
    colors = ['black', 'red', 'blue', 'green', 'orange', 'purple']
    
    for col_idx in range(6):
        ax1.plot(lh_data[:, 0, col_idx], 
                 lh_data[:, 1, col_idx], 
                 lh_data[:, 2, col_idx],
                 color=colors[col_idx], label=finger_names[col_idx], alpha=0.7)
    
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.set_title('Left Hand 3D Trajectory')
    ax1.legend(fontsize=8)
    
           
    ax2 = fig.add_subplot(122, projection='3d')
    for col_idx in range(6):
        ax2.plot(rh_data[:, 0, col_idx], 
                 rh_data[:, 1, col_idx], 
                 rh_data[:, 2, col_idx],
                 color=colors[col_idx], alpha=0.7)
    
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    ax2.set_title('Right Hand 3D Trajectory')
    
    plt.tight_layout()
    
    save_path = PROJECT_ROOT / f"robopianist/single_task/{task_name}_trajectory_3d.png"
    plt.savefig(save_path, dpi=150)
    print(f"3D : {save_path}")
    
    plt.show()


def main():
    """Entry point for trajectory inspection."""
    parser = argparse.ArgumentParser(description=' high_level_trajectories ')
    parser.add_argument('--task', type=str, default='Adieu_0', help='')
    parser.add_argument('--plot', action='store_true', help='')
    parser.add_argument('--plot3d', action='store_true', help='3D')
    args = parser.parse_args()
    
    print(f": {args.task}")
    
    try:
        lh_data, rh_data = load_trajectory(args.task)
    except FileNotFoundError as e:
        print(f": {e}")
        print("\n:")
        base_path = PROJECT_ROOT / "dataset/high_level_trajectories"
        files = sorted(base_path.glob("*_left_hand_action_list.npy"))
        tasks = set(f.stem.replace("_left_hand_action_list", "") for f in files)
        for task in sorted(tasks)[:20]:
            print(f"  {task}")
        print("  ...")
        return
    
          
    analyze_trajectory(lh_data, " (Left Hand)")
    analyze_trajectory(rh_data, " (Right Hand)")
    
        
    if args.plot:
        plot_trajectory(lh_data, rh_data, args.task)
    
    if args.plot3d:
        plot_3d_trajectory(lh_data, rh_data, args.task)


if __name__ == "__main__":
    main()
