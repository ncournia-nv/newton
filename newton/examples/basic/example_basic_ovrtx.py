# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

###########################################################################
# Example Basic OVRTX Viewer
#
# Demonstrates how to use the OVRTX viewer backend for high-fidelity
# RTX-based rendering of Newton physics simulations.
#
# This example creates a simple scene with falling shapes and renders it
# using OVRTX's ray tracing capabilities.
#
# Requirements:
# - ovrtx library must be installed and configured
# - usd-core package for USD export
#
# Command: python -m newton.examples basic_ovrtx
#
###########################################################################

from __future__ import annotations

import math
import os
import sys
import tempfile
from pathlib import Path

import warp as wp

import newton
import newton.examples


class Example:
    def __init__(self, viewer, args):
        # Simulation parameters
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = 10
        self.sim_dt = self.frame_dt / self.sim_substeps

        self.viewer = viewer

        # Build a simple scene
        builder = newton.ModelBuilder()

        # Add ground plane
        builder.add_ground_plane()

        # Add some falling shapes
        drop_z = 3.0

        # Sphere
        body_sphere = builder.add_body(xform=wp.transform(p=wp.vec3(0.0, 0.0, drop_z), q=wp.quat_identity()))
        builder.add_shape_sphere(body_sphere, radius=0.5)

        # Box
        body_box = builder.add_body(xform=wp.transform(p=wp.vec3(2.0, 0.0, drop_z + 1.0), q=wp.quat_identity()))
        builder.add_shape_box(body_box, hx=0.4, hy=0.4, hz=0.4)

        # Capsule
        body_capsule = builder.add_body(xform=wp.transform(p=wp.vec3(-2.0, 0.0, drop_z + 0.5), q=wp.quat_identity()))
        builder.add_shape_capsule(body_capsule, radius=0.3, half_height=0.6)

        # Finalize model
        self.model = builder.finalize()

        # Create solver
        self.solver = newton.solvers.SolverXPBD(self.model, iterations=10)

        # Create states
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()

        # Create collision pipeline
        self.collision_pipeline = newton.examples.create_collision_pipeline(self.model, args)
        self.contacts = self.model.collide(self.state_0, collision_pipeline=self.collision_pipeline)

        # Setup viewer
        self.viewer.set_model(self.model)

        # For OVRTX, we need to export the scene to USD first
        if hasattr(self.viewer, "export_scene_to_usd"):
            usd_path = "/tmp/newton_ovrtx_scene.usda"
            print(f"Exporting scene to USD: {usd_path}")
            self.viewer.export_scene_to_usd(usd_path)

            # Initialize OVRTX with the USD scene
            print("Initializing OVRTX renderer...")
            self.viewer.initialize(usd_scene_path=usd_path)
            print("OVRTX renderer initialized!")

            # Setup camera
            self._setup_camera()

        # Capture CUDA graph for performance
        self.capture()

    def _setup_camera(self):
        """Setup camera positions and orientations for OVRTX rendering."""
        # Create camera arrays
        num_cameras = getattr(self.viewer, "_num_cameras", 1)

        # Simple camera looking at the scene
        self.camera_positions = wp.zeros(num_cameras, dtype=wp.vec3, device=self.model.device)
        self.camera_orientations = wp.zeros(num_cameras, dtype=wp.quatf, device=self.model.device)

        # Set camera to look at origin from a distance
        camera_pos = wp.vec3(5.0, 5.0, 3.0)

        # Camera orientation pointing at origin
        # This is a simplified setup - in practice you'd compute the look-at quaternion
        camera_quat = wp.quat(0.0, 0.0, 0.0, 1.0)

        for i in range(num_cameras):
            self.camera_positions[i] = camera_pos
            self.camera_orientations[i] = camera_quat

    def capture(self):
        if wp.get_device().is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
        else:
            self.graph = None

    def simulate(self):
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()

            # Apply forces
            self.viewer.apply_forces(self.state_0)

            # Collide and solve
            self.contacts = self.model.collide(self.state_0, collision_pipeline=self.collision_pipeline)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)

            # Swap states
            (self.state_0, self.state_1) = (self.state_1, self.state_0)

        # Update simulation time
        self.sim_time += self.frame_dt

    def step(self):
        """Run one frame of simulation."""
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()

    def render(self):
        """Render the current state."""
        # For OVRTX, we call render_cameras with camera poses
        if hasattr(self.viewer, "render_cameras"):
            self.viewer.render_cameras(self.camera_positions, self.camera_orientations)
        else:
            # Fallback to normal log_state for other viewers
            self.viewer.log_state(self.state_0)

    def test_final(self):
        """Validation test called after simulation completes."""
        # Check that shapes have fallen and settled
        state = self.state_0

        # Get positions of the bodies
        body_q = state.body_q.numpy()

        # All bodies should have fallen below the starting height
        for i in range(self.model.body_count):
            pos_z = body_q[i][2]  # Z position
            assert pos_z < 2.0, f"Body {i} did not fall (z={pos_z})"

        print("✓ All bodies fell as expected")
        return True


def main():
    """Main entry point for running the example."""
    # Use Newton's standard parser which includes collision pipeline args
    parser = newton.examples.create_parser()

    # Add OVRTX-specific arguments
    parser.add_argument("--width", type=int, default=640, help="Render width")
    parser.add_argument("--height", type=int, default=480, help="Render height")
    parser.add_argument("--num_cameras", type=int, default=1, help="Number of cameras")
    parser.add_argument("--output_dir", type=str, default="ovrtx_output", help="Output directory for images")

    args = parser.parse_args()

    # OVRTX viewer requires custom initialization, so we can't use newton.examples.init()
    # Check if OVRTX is available
    try:
        from newton.viewer import ViewerOVRTX  # noqa: PLC0415
    except ImportError as e:
        print(f"Error: OVRTX viewer not available: {e}")
        print("Please ensure ovrtx library is installed and configured.")
        return 1

    # Create OVRTX viewer directly
    viewer = ViewerOVRTX(
        width=args.width,
        height=args.height,
        num_cameras=args.num_cameras,
        output_dir=args.output_dir,
        num_frames=args.num_frames,
    )

    # Create example
    try:
        example = Example(viewer, args)
    except Exception as e:
        print(f"Error creating example: {e}")
        import traceback  # noqa: PLC0415

        traceback.print_exc()
        return 1

    # Run simulation loop
    print(f"Running simulation for {args.num_frames} frames...")
    for frame in range(args.num_frames):
        if not viewer.is_running():
            break

        viewer.begin_frame(example.sim_time)
        example.step()
        example.render()
        viewer.end_frame()

        if frame % 10 == 0:
            print(f"  Frame {frame}/{args.num_frames}")

    print("Simulation complete!")

    # Run validation test if requested
    if args.test:
        try:
            result = example.test_final()
            if not result:
                print("Test failed!")
                return 1
        except Exception as e:
            print(f"Test failed with exception: {e}")
            return 1

    # Close viewer
    viewer.close()

    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
