#define SURFACE_LOAD_ENABLE_WIND
#define TEXTURE_SLOT_NONUNIFORM
#include "globals.hlsli"
#include "ShaderInterop_Renderer.h"
#include "surfaceHF.hlsli"
#include "raytracingHF.hlsli"

// This shader extracts per pixel velocity based on the primitiveID
//	It can run in uniform and divergent manner based on previous primitiveID classification


StructuredBuffer<PrimitiveVisibilityTile> primitive_binned_tiles : register(t0);

RWTexture2D<float2> output_velocity : register(u0);

[numthreads(VISIBILITY_BLOCKSIZE * VISIBILITY_BLOCKSIZE, 1, 1)]
void main(uint Gid : SV_GroupID, uint groupIndex : SV_GroupIndex)
{
	const uint2 GTid = remap_lane_quads(groupIndex);

#ifdef PRIMITIVEID_UNIFORM
	const uint tile_offset = 0;
#else
	const uint tile_offset = GetCamera().visibility_tilecount_flat;
#endif // PRIMITIVEID_UNIFORM

	PrimitiveVisibilityTile primitive_tile = primitive_binned_tiles[tile_offset + Gid];

	const uint2 tileID = unpack_pixel(primitive_tile.visibility_tile_id);
	const uint2 pixel = tileID * VISIBILITY_BLOCKSIZE + GTid;

	const float2 uv = ((float2)pixel + 0.5) * GetCamera().internal_resolution_rcp;

	[branch]
	if (!GetCamera().is_uv_inside_scissor(uv))
	{
		output_velocity[pixel] = 0;
		return;
	}

	RayDesc ray = CreateCameraRay(pixel);

#ifdef PRIMITIVEID_UNIFORM
	const uint primitiveID = primitive_tile.primitiveID;
#else
	const uint primitiveID = texture_primitiveID[pixel];
#endif // PRIMITIVEID_UNIFORM

	float3 pre;
	float3 cur;
	[branch]
	if (primitiveID != 0)
	{
		PrimitiveID prim;
		prim.init();
		prim.unpack(primitiveID);

		Surface surface;
		surface.init();

		[branch]
		if (surface.load(prim, ray.Origin, ray.Direction))
		{
			pre = surface.pre;
			cur = surface.cur;
		}
	}
	else
	{
		pre = ray.Origin + ray.Direction * GetCamera().z_far;
		cur = pre;
	}

	// WEBridge (mygame docs/11076 §3.2): both frames' positions go through the same sums, the view first and then the projection. A world position
	//	is rounded to a part of a pixel near the eye. Against the pixel's own exact place that rounding read as motion, up to a fifth of a pixel,
	//	on a surface that stood still, and the temporal smoothing then took some of its pixels for moving ones. Here it cancels.
	float4 pos2D = mul(GetCamera().projection, mul(GetCamera().view, float4(cur, 1)));
	float4 pos2DPrev = mul(GetCamera().previous_projection, mul(GetCamera().previous_view, float4(pre, 1)));
	if (pos2DPrev.w > 0)
	{
		pos2D.xy /= pos2D.w;
		pos2DPrev.xy /= pos2DPrev.w;
		float2 velocity = ((pos2DPrev.xy - GetCamera().temporalaa_jitter_prev) - (pos2D.xy - GetCamera().temporalaa_jitter)) * float2(0.5, -0.5);
		output_velocity[pixel] = clamp(velocity, -1, 1);
	}
}
