import tkinter as tk
from tkinter import ttk
from feature import FeatureVector
from typing import Optional, Dict
import threading


class FeatureVectorVisualizer:
    """GUI window to display FeatureVector data with progress bars and value labels."""

    def __init__(self, width: int = 600, height: int = 800):
        self.width = width
        self.height = height
        self.window: Optional[tk.Tk] = None
        self.progress_bars: Dict[str, ttk.Progressbar] = {}
        self.value_labels: Dict[str, tk.Label] = {}
        self.bool_labels: Dict[str, tk.Label] = {}
        self.current_flat_dict: Dict[str, float] = {}

    def create_window(self) -> tk.Tk:
        """Create and setup the GUI window."""
        if self.window is not None:
            return self.window

        self.window = tk.Tk()
        self.window.title("FeatureVector Visualizer")
        self.window.geometry(f"{self.width}x{self.height}")

        # Create main frame with scrollbar
        main_frame = ttk.Frame(self.window)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Canvas with scrollbar for many features
        canvas = tk.Canvas(main_frame, bg="white")
        scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all")),
        )

        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        # Pack canvas and scrollbar
        canvas.pack(side="left", fill=tk.BOTH, expand=True)
        scrollbar.pack(side="right", fill="y")

        # Store reference to scrollable frame for later population
        self.scrollable_frame = scrollable_frame
        return self.window

    def update_visualization(self, feature_vector: FeatureVector) -> None:
        """Update the visualization with new FeatureVector data."""
        self.current_flat_dict = feature_vector.to_flat_dict()

        if self.window is None:
            self.create_window()

        # Clear existing widgets
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()

        self.progress_bars.clear()
        self.value_labels.clear()
        self.bool_labels.clear()

        # Determine scale for progress bars (normalize to [-1, 1] range for most variables)
        for key, value in self.current_flat_dict.items():
            # Create a frame for each feature
            feature_frame = ttk.Frame(self.scrollable_frame)
            feature_frame.pack(fill=tk.X, pady=5, padx=5)

            # Label with feature name
            label = tk.Label(
                feature_frame,
                text=f"{key}: ",
                width=25,
                anchor="w",
                font=("Arial", 9),
            )
            label.pack(side=tk.LEFT, padx=5)

            # Handle boolean values
            if isinstance(value, bool):
                # Display boolean as ON/OFF with colored background
                bool_text = "ON" if value else "OFF"
                bool_color = "lightgreen" if value else "lightcoral"
                value_label = tk.Label(
                    feature_frame,
                    text=bool_text,
                    width=12,
                    anchor="center",
                    font=("Arial", 9, "bold"),
                    bg=bool_color,
                )
                value_label.pack(side=tk.LEFT, padx=5)
                self.bool_labels[key] = value_label

            # Handle numeric values
            elif isinstance(value, (int, float)):
                # Normalize value to [0, 1] range for display
                # Assuming values are typically in [-1, 1] range
                normalized = (value + 1.0) / 2.0
                normalized = max(0.0, min(1.0, normalized))  # Clamp to [0, 1]

                progress = ttk.Progressbar(
                    feature_frame,
                    length=300,
                    mode="determinate",
                    value=normalized * 100,
                )
                progress.pack(side=tk.LEFT, padx=5, expand=True, fill=tk.X)
                self.progress_bars[key] = progress

                # Value label
                value_label = tk.Label(
                    feature_frame,
                    text=f"{value:.4f}",
                    width=12,
                    anchor="w",
                    font=("Arial", 9),
                )
                value_label.pack(side=tk.LEFT, padx=5)
                self.value_labels[key] = value_label

        # Update geometry
        self.scrollable_frame.update_idletasks()

    def show(self, feature_vector: FeatureVector) -> None:
        """Display the window with the given FeatureVector."""
        self.update_visualization(feature_vector)
        self.window.deiconify()

    def update(self, feature_vector: FeatureVector) -> None:
        """Update existing visualization with new FeatureVector data."""
        if self.window is None:
            self.show(feature_vector)
            return

        self.current_flat_dict = feature_vector.to_flat_dict()

        # Update existing progress bars and labels
        for key, value in self.current_flat_dict.items():
            # Update boolean labels
            if isinstance(value, bool):
                if key in self.bool_labels:
                    bool_text = "ON" if value else "OFF"
                    bool_color = "lightgreen" if value else "lightcoral"
                    self.bool_labels[key].config(text=bool_text, bg=bool_color)

            # Update numeric progress bars and labels
            elif isinstance(value, (int, float)):
                if key in self.progress_bars:
                    normalized = (value + 1.0) / 2.0
                    normalized = max(0.0, min(1.0, normalized))
                    self.progress_bars[key]["value"] = normalized * 100

                if key in self.value_labels:
                    self.value_labels[key].config(text=f"{value:.4f}")

        # Refresh the window
        if self.window is not None:
            self.window.update()

    def run(self, feature_vector: Optional[FeatureVector] = None) -> None:
        """Run the visualization window (blocking call)."""
        if feature_vector is not None:
            self.show(feature_vector)
        elif self.window is None:
            self.create_window()

        if self.window is not None:
            self.window.mainloop()

    def close(self) -> None:
        """Close the visualization window."""
        if self.window is not None:
            self.window.destroy()
            self.window = None


# Example usage:
if __name__ == "__main__":
    # Create a sample FeatureVector
    import numpy as np

    sample_feature = FeatureVector(
        speed_norm=0.5,
        speed_ema_norm=0.45,
        forward_speed_norm=0.6,
        lateral_speed_norm=0.1,
        lateral_error_norm=-0.2,
        heading_error_norm=0.15,
        track_progress=0.3,
        progress_delta=0.02,
        acceleration_norm=0.05,
        angular_velocity_norm=0.1,
        velocity_local=np.array([0.5, 0.0, 0.1]),
        position_delta_local=np.array([0.1, 0.0, 0.02]),
        to_centerline_local=np.array([0.05, 0.0, -0.1]),
        lateral_error_5m=-0.15,
        heading_error_5m=0.12,
        lateral_error_15m=-0.1,
        heading_error_15m=0.08,
        lateral_error_30m=-0.05,
        heading_error_30m=0.03,
        distance_to_left_wall=5.0,
        distance_to_right_wall=4.5,
        is_touching_left_wall=False,
        is_touching_right_wall=False,
    )

    visualizer = FeatureVectorVisualizer()
    visualizer.run(sample_feature)
