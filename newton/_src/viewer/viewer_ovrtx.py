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

"""OVRTX Renderer backend for Newton physics simulations.

This backend uses the ovrtx library for high-fidelity RTX-based rendering,
providing ray-traced rendering capabilities for Newton simulations.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
from pathlib import Path

import warp as wp

from ..core.types import override
from .viewer import ViewerBase

# Set environment variables for OVRTX before importing
os.environ["OVRTX_SKIP_USD_CHECK"] = "1"

# Set LD_PRELOAD if needed (libcarb.so) - MUST be done before importing ovrtx
libcarb_path = Path.home() / "dev/kit.0/kit/_build/linux-x86_64/release/libcarb.so"
if libcarb_path.exists() and "LD_PRELOAD" not in os.environ:
    os.environ["LD_PRELOAD"] = str(libcarb_path)

# Try to import ovrtx dependencies
try:
    # Add ovrtx Python bindings to path if available
    ovrtx_bindings_path = Path.home() / "dev/kit.0/rendering/ovrtx/public/bindings/python"
    if ovrtx_bindings_path.exists() and str(ovrtx_bindings_path) not in sys.path:
        sys.path.insert(0, str(ovrtx_bindings_path))

    # Set library path hint before importing ovrtx
    try:
        from ovrtx._src import bindings

        bindings.OVRTX_LIBRARY_PATH_HINT = str(Path.home() / "dev/kit.0/rendering/_build/linux-x86_64/release")
    except (ImportError, AttributeError):
        pass

    from ovrtx import Renderer, RendererConfig

    OVRTX_AVAILABLE = True
except ImportError:
    Renderer = RendererConfig = None
    OVRTX_AVAILABLE = False


@wp.kernel
def _create_camera_transforms_kernel(
    positions: wp.array(dtype=wp.vec3),  # type: ignore
    orientations: wp.array(dtype=wp.quatf),  # type: ignore
    transforms: wp.array(dtype=wp.mat44d),  # type: ignore
):
    """Kernel to create camera transforms from positions and orientations.

    Converts Newton camera poses (position + quaternion) to OVRTX's column-major
    4x4 transformation matrices.

    Args:
        positions: Array of camera positions, shape (num_cameras,)
        orientations: Array of camera orientations (xyzw quaternions), shape (num_cameras,)
        transforms: Output array of camera transforms, shape (num_cameras,)
    """
    i = wp.tid()
    pos = positions[i]
    quat = orientations[i]

    # Quaternion to rotation matrix (3x3)
    qx, qy, qz, qw = quat[0], quat[1], quat[2], quat[3]

    # Row 0
    r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
    r01 = 2.0 * (qx * qy - qw * qz)
    r02 = 2.0 * (qx * qz + qw * qy)

    # Row 1
    r10 = 2.0 * (qx * qy + qw * qz)
    r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
    r12 = 2.0 * (qy * qz - qw * qx)

    # Row 2
    r20 = 2.0 * (qx * qz - qw * qy)
    r21 = 2.0 * (qy * qz + qw * qx)
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)

    # Build 4x4 homogeneous transform matrix in COLUMN-MAJOR order for OVRTX
    _0 = wp.float64(0.0)
    _1 = wp.float64(1.0)
    transforms[i] = wp.mat44d(  # type: ignore
        wp.float64(r00),
        wp.float64(r10),
        wp.float64(r20),
        _0,
        wp.float64(r01),
        wp.float64(r11),
        wp.float64(r21),
        _0,
        wp.float64(r02),
        wp.float64(r12),
        wp.float64(r22),
        _0,
        wp.float64(float(pos[0])),
        wp.float64(float(pos[1])),
        wp.float64(float(pos[2])),
        _1,
    )


@wp.kernel
def _sync_newton_transforms_kernel(
    ovrtx_transforms: wp.array(dtype=wp.mat44d),  # type: ignore
    shape_body_indices: wp.array(dtype=wp.int32),  # type: ignore
    shape_transforms: wp.array(dtype=wp.transformf),  # type: ignore
    body_q: wp.array(dtype=wp.transformf),  # type: ignore
):
    """Kernel to sync Newton physics transforms to OVRTX render transforms.

    Converts Newton's wp.transformf (position + quaternion) to OVRTX's wp.mat44d
    (4x4 column-major matrix) for each shape in the scene, accounting for both
    body transforms and shape-local transforms.

    Args:
        ovrtx_transforms: Output array of OVRTX transforms, shape (num_shapes,)
        shape_body_indices: Newton body indices for each shape, shape (num_shapes,)
        shape_transforms: Shape-local transforms, shape (num_shapes,)
        body_q: Newton body transforms from state.body_q, shape (num_bodies,)
    """
    i = wp.tid()
    body_idx = shape_body_indices[i]

    # Static shapes (body_idx == -1) use only their local transform
    if body_idx == -1:
        world_transform = shape_transforms[i]
    else:
        # Dynamic shapes: compose body transform with shape-local transform
        body_transform = body_q[body_idx]
        shape_local = shape_transforms[i]
        world_transform = wp.transform_multiply(body_transform, shape_local)

    # Convert to column-major 4x4 matrix and transpose for OVRTX
    ovrtx_transforms[i] = wp.transpose(wp.mat44d(wp.math.transform_to_matrix(world_transform)))


@wp.kernel
def _extract_tile_from_tiled_buffer_kernel(
    tiled_buffer: wp.array(dtype=wp.uint8, ndim=3),  # type: ignore (tiled_height, tiled_width, 4)
    tile_buffer: wp.array(dtype=wp.uint8, ndim=3),  # type: ignore (height, width, 4)
    tile_x: int,
    tile_y: int,
    tile_width: int,
    tile_height: int,
):
    """Extract a single tile from a tiled buffer.

    Args:
        tiled_buffer: Input tiled buffer, shape (tiled_height, tiled_width, 4)
        tile_buffer: Output buffer for single tile, shape (tile_height, tile_width, 4)
        tile_x: Tile position in x (horizontal)
        tile_y: Tile position in y (vertical)
        tile_width: Width of each tile
        tile_height: Height of each tile
    """
    y, x = wp.tid()

    # Calculate source position in tiled buffer
    src_x = tile_x * tile_width + x
    src_y = tile_y * tile_height + y

    # Copy RGBA channels
    tile_buffer[y, x, 0] = tiled_buffer[src_y, src_x, 0]
    tile_buffer[y, x, 1] = tiled_buffer[src_y, src_x, 1]
    tile_buffer[y, x, 2] = tiled_buffer[src_y, src_x, 2]
    tile_buffer[y, x, 3] = tiled_buffer[src_y, src_x, 3]


class ViewerOVRTX(ViewerBase):
    """OVRTX viewer backend for Newton physics simulations.

    This backend uses the ovrtx library for high-fidelity RTX-based rendering,
    providing ray-traced rendering capabilities with support for multiple cameras
    and tiled rendering for multi-world scenarios.

    Example:
        ```python
        import newton
        from newton.viewer import ViewerOVRTX

        # Create viewer with OVRTX backend
        viewer = ViewerOVRTX(width=640, height=480, num_cameras=4)
        viewer.set_model(model)

        # Export scene to USD and initialize renderer
        usd_path = "scene.usda"
        viewer.export_scene_to_usd(usd_path)
        viewer.initialize(usd_scene_path=usd_path)

        # Render simulation
        while viewer.is_running():
            viewer.begin_frame(time)
            viewer.log_state(state)
            viewer.render_cameras(camera_positions, camera_orientations)
            viewer.end_frame()

        viewer.close()
        ```
    """

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        num_cameras: int = 1,
        output_dir: str | None = None,
        num_frames: int | None = None,
    ):
        """Initialize the OVRTX viewer backend.

        Args:
            width: Width of each rendered image in pixels
            height: Height of each rendered image in pixels
            num_cameras: Number of cameras to render (typically matches num_worlds)
            output_dir: Optional directory to save rendered images
            num_frames: Optional maximum number of frames to render

        Raises:
            ImportError: If ovrtx library is not available
            RuntimeError: If USD library conflict is detected
        """
        if not OVRTX_AVAILABLE:
            raise ImportError(
                "ovrtx library is required for ViewerOVRTX. Please ensure ovrtx is installed and configured properly."
            )

        # Check for USD library conflict
        try:
            # If we get here, usd-core is loaded. Warn about potential conflicts.
            import warnings  # noqa: PLC0415

            from pxr import Usd  # noqa: F401, PLC0415

            warnings.warn(
                "\n"
                "================================================================================\n"
                "WARNING: USD library conflict detected!\n"
                "================================================================================\n"
                "Newton uses 'usd-core' from PyPI, but OVRTX requires Kit's USD build.\n"
                "These two USD libraries have symbol conflicts and will likely crash.\n"
                "\n"
                "This is a known limitation. Workarounds:\n"
                "  1. Use Isaac Lab's Kit-based Python environment (recommended)\n"
                "  2. Use separate processes for physics and rendering\n"
                "  3. Use alternative Newton viewers (ViewerGL, ViewerUSD, ViewerRerun)\n"
                "\n"
                "See newton/_src/viewer/OVRTX_README.md for details.\n"
                "================================================================================\n",
                RuntimeWarning,
                stacklevel=2,
            )
        except ImportError:
            # USD not loaded yet - this is actually better, but still risky
            pass

        super().__init__()

        self._width = width
        self._height = height
        self._num_cameras = num_cameras
        self._output_dir = Path(output_dir) if output_dir else None
        self._num_frames = num_frames

        # OVRTX renderer state
        self._renderer: Renderer | None = None
        self._usd_handles: list = []
        self._camera_binding = None
        self._shape_binding = None
        self._render_product_paths: list[str] = []
        self._initialized_scene = False

        # Frame tracking
        self._frame_counter: int = 0

        # Calculate tiled dimensions for multi-camera rendering
        self._num_tiles_per_side = math.ceil(math.sqrt(self._num_cameras))
        self._tiled_width = self._num_tiles_per_side * self._width
        self._tiled_height = self._num_tiles_per_side * self._height

        # Output buffers (allocated in initialize())
        self._output_buffers: dict[str, wp.array] = {}

        # Camera state
        self._camera_positions: wp.array | None = None
        self._camera_orientations: wp.array | None = None

        # Shape tracking for physics sync
        self._shape_body_indices: wp.array | None = None
        self._shape_transforms: wp.array | None = None

    def initialize(self, usd_scene_path: str | None = None):
        """Initialize the OVRTX renderer.

        Args:
            usd_scene_path: Optional path to USD scene to load. If provided,
                           cameras will be injected into this file. If not
                           provided, only cameras are created.
        """
        print("Creating OVRTX renderer...")
        OVRTX_CONFIG = RendererConfig(
            startup_options={
                "crashreporter/dumpDir": "/tmp",
                "log/file": "/tmp/ovrtx_newton_viewer.log",
            }
        )
        self._renderer = Renderer(OVRTX_CONFIG)
        assert self._renderer, "Renderer should be valid after creation"
        print("OVRTX renderer created successfully!")

        # Initialize output buffers
        self._initialize_output()

        # Setup scene with USD
        if usd_scene_path is not None:
            # Inject cameras into USD
            print("[OVRTX] Injecting camera definitions...")
            combined_usd_path = self._inject_cameras_into_usd(usd_scene_path)

            # Load scene into OVRTX
            print("[OVRTX] Loading scene into OVRTX...")
            handle = self._renderer.add_usd(combined_usd_path, path_prefix=None)
            self._usd_handles.append(handle)
            print(f"   ✓ Scene loaded (handle: {handle})")

            self._initialized_scene = True

            # Create binding for camera transforms
            camera_paths = [f"/Cameras/Camera_{i}" for i in range(self._num_cameras)]

            print("\n[DEBUG] OVRTX Camera Binding Setup:")
            print(f"  Total cameras: {self._num_cameras}")
            print(f"  Camera paths: {camera_paths}")

            self._camera_binding = self._renderer.bind_attribute(
                prim_paths=camera_paths,
                attribute_name="omni:fabric:worldMatrix",
                semantic="transform_4x4",
                prim_mode="must_exist",
            )

            if self._camera_binding is not None:
                print("  ✓ Camera binding created successfully")
            else:
                print("  ✗ WARNING: Camera binding is None!")

            # Setup shape bindings for Newton physics sync
            self._setup_shape_bindings()

    def _inject_cameras_into_usd(self, usd_scene_path: str) -> str:
        """Inject camera and render product definitions into a USD file.

        Args:
            usd_scene_path: Path to the USD scene file

        Returns:
            Path to the combined USD file with cameras injected
        """
        # Read the original USD
        with open(usd_scene_path) as f:
            original_usd = f.read()

        # Generate camera USD content
        camera_parts = []
        camera_parts.append('\ndef Scope "Cameras"\n{\n')

        # Create cameras
        for cam_idx in range(self._num_cameras):
            camera_name = f"Camera_{cam_idx}"
            camera_parts.append(f'''
    def Camera "{camera_name}" (
        prepend apiSchemas = ["OmniRtxCameraAutoExposureAPI_1", "OmniRtxCameraExposureAPI_1"]
    ) {{
        float focalLength = 18.0
        float horizontalAperture = 20.955
        float verticalAperture = 15.2908
        token projection = "perspective"
        float2 clippingRange = (0.01, 10000000)
        bool omni:rtx:autoExposure:enabled = 1
        matrix4d xformOp:transform = ( (1,0,0,0), (0,1,0,0), (0,0,1,0), (0,0,0,1) )
        uniform token[] xformOpOrder = ["xformOp:transform"]
    }}
''')

        camera_parts.append("}\n")

        # Add Render scope with single tiled RenderProduct
        camera_parts.append('\ndef Scope "Render"\n{\n')

        # Build camera relationship list
        camera_rel_list = ", ".join([f"</Cameras/Camera_{i}>" for i in range(self._num_cameras)])

        print("\n[DEBUG] OVRTX Tiled Resolution:")
        print(f"  Individual camera resolution: {self._width} x {self._height}")
        print(f"  Number of cameras: {self._num_cameras}")
        print(f"  Tiles per side: {self._num_tiles_per_side}")
        print(f"  Total tiled resolution: {self._tiled_width} x {self._tiled_height}")

        render_product_path = "/Render/RenderProduct"
        self._render_product_paths.append(render_product_path)

        camera_parts.append(f"""
    def RenderProduct "RenderProduct" (
        prepend apiSchemas = ["OmniRtxSettingsCommonAdvancedAPI_1"]
    ) {{
        rel camera = [{camera_rel_list}]
        token omni:rtx:background:source:type = "domeLight"
        token omni:rtx:rendermode = "RealTimePathTracing"
        token[] omni:rtx:waitForEvents = ["AllLoadingFinished", "OnlyOnFirstRequest"]
        rel orderedVars = </Render/Vars/LdrColor>
        uniform int2 resolution = ({self._tiled_width}, {self._tiled_height})
    }}

    def "Vars"
    {{
        def RenderVar "LdrColor"
        {{
            uniform string sourceName = "LdrColor"
        }}
    }}
""")

        camera_parts.append("}\n")
        camera_content = "".join(camera_parts)

        # Append to original USD
        combined_usd = original_usd.rstrip() + "\n\n" + camera_content

        # Save to temp file
        Path("/tmp/ovrtx_newton").mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".usda", delete=False, dir="/tmp/ovrtx_newton") as f:
            f.write(combined_usd)
            temp_path = f.name

        print(f"   Created combined USD: {temp_path}")
        return temp_path

    def _setup_shape_bindings(self):
        """Setup OVRTX bindings for Newton shapes to sync with physics.

        This creates bindings for all shapes that need to be updated each frame
        from Newton's physics state.
        """
        if self.model is None:
            print("[OVRTX] No model set, skipping shape bindings")
            return

        # Get all shape paths from Newton model
        # Filter to shapes that should be rendered
        shape_paths = []
        shape_body_indices = []
        shape_transforms = []

        for s in range(self.model.shape_count):
            # Skip shapes from worlds beyond max_worlds limit
            shape_world = self.model.shape_world.numpy()[s]
            if not self._should_render_world(shape_world):
                continue

            # Build shape path (matches what we'll use in USD export)
            shape_name = f"/Shapes/shape_{s}"
            shape_paths.append(shape_name)

            # Store body index and shape transform for physics sync
            body_idx = int(self.model.shape_body.numpy()[s])
            shape_body_indices.append(body_idx)
            shape_transforms.append(self.model.shape_transform[s])

        if len(shape_paths) == 0:
            print("[OVRTX] No shapes found for binding")
            return

        print("\n[DEBUG] OVRTX Shape Binding Setup:")
        print(f"  Total shapes: {len(shape_paths)}")
        print(f"  Example paths: {shape_paths[:5]}")

        # Create OVRTX binding for all shapes at once
        self._shape_binding = self._renderer.bind_attribute(
            prim_paths=shape_paths,
            attribute_name="omni:fabric:worldMatrix",
            semantic="transform_4x4",
            prim_mode="must_exist",
        )

        if self._shape_binding is not None:
            print("  ✓ Shape binding created successfully")
            # Store shape data for later lookup
            self._shape_body_indices = wp.array(shape_body_indices, dtype=wp.int32, device=self.device)
            self._shape_transforms = wp.array(shape_transforms, dtype=wp.transformf, device=self.device)
        else:
            print("  ✗ WARNING: Shape binding is None!")

    def _initialize_output(self):
        """Initialize output buffers for rendered data."""
        # RGBA buffer: (num_cameras, height, width, 4) of uint8
        self._output_buffers["rgba"] = wp.zeros(
            (self._num_cameras, self._height, self._width, 4), dtype=wp.uint8, device=self.device
        )
        # Create RGB view that references the same underlying array as RGBA, but only first 3 channels
        self._output_buffers["rgb"] = self._output_buffers["rgba"][:, :, :, :3]

    def export_scene_to_usd(self, output_path: str):
        """Export the Newton scene to a USD file.

        This creates a USD representation of the Newton model's geometry
        that can be loaded into OVRTX for rendering.

        Args:
            output_path: Path to save the USD file
        """
        try:
            from pxr import Gf, Usd, UsdGeom  # noqa: PLC0415
        except ImportError as e:
            raise ImportError("usd-core package is required for USD export. Install with: pip install usd-core") from e

        if self.model is None:
            raise RuntimeError("Model must be set before exporting to USD")

        print(f"Exporting Newton scene to USD: {output_path}")

        # Create USD stage
        stage = Usd.Stage.CreateNew(output_path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)

        # Create root
        root = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(root.GetPrim())

        # Create Shapes scope
        UsdGeom.Scope.Define(stage, "/Shapes")

        # Export each shape as a mesh
        shape_count = self.model.shape_count
        for s in range(shape_count):
            # Skip shapes from worlds beyond max_worlds limit
            shape_world = self.model.shape_world.numpy()[s]
            if not self._should_render_world(shape_world):
                continue

            shape_name = f"/Shapes/shape_{s}"

            # Get shape geometry (simplified - just create a placeholder mesh)
            # TODO: Implement full geometry export based on shape type
            mesh_prim = UsdGeom.Mesh.Define(stage, shape_name)

            # Set basic properties
            mesh_prim.CreatePointsAttr([Gf.Vec3f(0, 0, 0)])
            mesh_prim.CreateFaceVertexCountsAttr([3])
            mesh_prim.CreateFaceVertexIndicesAttr([0, 0, 0])

        # Save stage
        stage.GetRootLayer().Save()
        print(f"✓ USD scene exported to: {output_path}")

    def render_cameras(
        self,
        camera_positions: wp.array,
        camera_orientations: wp.array,
    ):
        """Render the scene from multiple camera viewpoints.

        Args:
            camera_positions: Array of camera positions, shape (num_cameras, 3)
            camera_orientations: Array of camera quaternions (xyzw), shape (num_cameras, 4)
        """
        if not self._initialized_scene:
            raise RuntimeError("Scene not initialized. Call initialize() first.")

        num_cameras = len(camera_positions)
        if num_cameras != self._num_cameras:
            raise ValueError(f"Expected {self._num_cameras} cameras, got {num_cameras}")

        # Create camera transforms array
        camera_transforms = wp.zeros(num_cameras, dtype=wp.mat44d, device=self.device)

        # Launch kernel to populate transforms
        wp.launch(
            kernel=_create_camera_transforms_kernel,
            dim=num_cameras,
            inputs=[camera_positions, camera_orientations, camera_transforms],
            device=self.device,
        )

        # Update camera transforms in the scene using the binding
        if self._camera_binding is not None:
            with self._camera_binding.map(device="cuda", device_id=0) as attr_mapping:
                wp_transforms_view = wp.from_dlpack(attr_mapping.tensor, dtype=wp.mat44d)
                wp.copy(wp_transforms_view, camera_transforms)

        # Update shape transforms from Newton physics
        self._update_shape_transforms()

        # Render using OVRTX
        if self._renderer is not None and len(self._render_product_paths) > 0:
            try:
                render_product_set = set(self._render_product_paths)

                products = self._renderer.step(render_products=render_product_set, delta_time=1.0 / 60.0)

                # Extract rendered images
                product_path = self._render_product_paths[0]
                if product_path in products:
                    product = products[product_path]

                    if len(product.frames) > 0:
                        frame = product.frames[0]

                        # Extract LdrColor (RGBA) if available
                        if "LdrColor" in frame.render_vars:
                            with frame.render_vars["LdrColor"].map(device="cuda") as mapping:
                                tiled_data = wp.from_dlpack(mapping.tensor)

                                # Extract individual tiles for each camera
                                for cam_idx in range(self._num_cameras):
                                    tile_x = cam_idx % self._num_tiles_per_side
                                    tile_y = cam_idx // self._num_tiles_per_side

                                    wp.launch(
                                        kernel=_extract_tile_from_tiled_buffer_kernel,
                                        dim=(self._height, self._width),
                                        inputs=[
                                            tiled_data,
                                            self._output_buffers["rgba"][cam_idx],
                                            tile_x,
                                            tile_y,
                                            self._width,
                                            self._height,
                                        ],
                                        device=self.device,
                                    )

                                    # Save image if output directory is specified
                                    if self._output_dir is not None:
                                        self._save_image(cam_idx)

            except Exception as e:
                print(f"Warning: OVRTX rendering failed: {e}")
                import traceback  # noqa: PLC0415

                traceback.print_exc()

    def _update_shape_transforms(self):
        """Update shape transforms from Newton physics state to OVRTX."""
        if self._shape_binding is None or self._shape_body_indices is None:
            return

        if self.model is None:
            return

        # Get current physics state
        state = self.model.state()

        # Map OVRTX transforms and update from Newton
        with self._shape_binding.map(device="cuda", device_id=0) as attr_mapping:
            ovrtx_transforms = wp.from_dlpack(attr_mapping.tensor, dtype=wp.mat44d)

            # Launch kernel to sync transforms
            wp.launch(
                kernel=_sync_newton_transforms_kernel,
                dim=len(self._shape_body_indices),
                inputs=[ovrtx_transforms, self._shape_body_indices, self._shape_transforms, state.body_q],
                device=self.device,
            )

    def _save_image(self, camera_idx: int):
        """Save rendered image to disk.

        Args:
            camera_idx: Camera index for filename
        """
        if self._output_dir is None:
            return

        try:
            from PIL import Image  # noqa: PLC0415

            # Convert warp array to numpy
            rendered_data_np = self._output_buffers["rgba"][camera_idx].numpy()

            # Create output directory if needed
            self._output_dir.mkdir(parents=True, exist_ok=True)

            # Save as PNG
            image = Image.fromarray(rendered_data_np, mode="RGBA")
            output_path = self._output_dir / f"frame_{self._frame_counter:06d}_cam_{camera_idx:04d}.png"
            image.save(output_path)

            # Only print for first camera and first few frames
            if camera_idx == 0 and self._frame_counter <= 5:
                print(f"[OVRTX] Saved rendered image: {output_path}")

        except Exception as e:
            print(f"Warning: Failed to save image for camera {camera_idx}: {e}")

    @override
    def begin_frame(self, time):
        """Begin a new frame."""
        super().begin_frame(time)
        self._frame_counter += 1

    @override
    def end_frame(self):
        """End the current frame."""
        pass

    @override
    def is_running(self) -> bool:
        """Check if the viewer should continue running."""
        if self._num_frames is not None:
            return self._frame_counter < self._num_frames
        return True

    @override
    def close(self):
        """Close the viewer and release resources."""
        if self._camera_binding:
            try:
                self._camera_binding.unbind()
            except Exception as e:
                print(f"Warning: Error unbinding camera transforms: {e}")
            self._camera_binding = None

        if self._shape_binding:
            try:
                self._shape_binding.unbind()
            except Exception as e:
                print(f"Warning: Error unbinding shape transforms: {e}")
            self._shape_binding = None

        if self._renderer:
            # Remove any USD content we added
            for handle in self._usd_handles:
                try:
                    self._renderer.remove_usd(handle)
                except Exception as e:
                    print(f"Warning: Error removing USD: {e}")
            self._usd_handles.clear()

            self._renderer = None

        self._render_product_paths.clear()
        self._initialized_scene = False

    # Implement abstract methods from ViewerBase with no-op implementations
    # since OVRTX handles rendering differently

    @override
    def log_mesh(
        self,
        name,
        points: wp.array,
        indices: wp.array,
        normals: wp.array | None = None,
        uvs: wp.array | None = None,
        hidden=False,
        backface_culling=True,
    ):
        """No-op for OVRTX - geometry is loaded via USD."""
        pass

    @override
    def log_instances(self, name, mesh, xforms, scales, colors, materials, hidden=False):
        """No-op for OVRTX - instances are managed via USD."""
        pass

    @override
    def log_lines(self, name, starts, ends, colors, width: float = 0.01, hidden=False):
        """No-op for OVRTX - lines not yet implemented."""
        pass

    @override
    def log_points(self, name, points, radii, colors, hidden=False):
        """No-op for OVRTX - points not yet implemented."""
        pass

    @override
    def log_array(self, name, array):
        """No-op for OVRTX."""
        pass

    @override
    def log_scalar(self, name, value):
        """No-op for OVRTX."""
        pass
