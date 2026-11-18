# Course surface provenance

The ground surface was generated with the built-in image generation tool on
18 November 2026, using the user's first attached overhead course as the edit
target and the second attachment as object-style context. It is a reconstructed
visual reference, not a metrically surveyed copy. Physical cones and barricades
are modelled separately in `scene.py`, so their height, depth and contacts exist
in MuJoCo rather than being painted into the flat texture.

Saved asset: `course_asphalt.png`.

Final image-generation prompt:

> Edit target is the FIRST attached image: the overhead gray asphalt IGVC course
> with white painted double boundaries and open ends at the top. SECOND attached
> image is a supporting reference for obstacle style only. Create a flat
> orthographic overhead ground texture for a robotics simulator, preserving the
> FIRST image's exact white boundary layout, proportions and top opening, on
> continuous natural rough gray asphalt. Remove black scribbles, isolated colored
> specks and any vehicle, cones, barricades, sensor rays, user interface, grids or
> shadows. Do NOT add cones or barricades to this ground texture: those will be
> actual 3D collision objects in the simulator. Preserve the full course within
> the image, white lines clean but realistically worn, uniform neutral daylight,
> perfectly top-down no perspective, no text, no borders. This raster is the
> ground surface asset; a rendered scene with physical cones and barricades will
> be made separately. Aspect ratio about 7:6, high resolution.
