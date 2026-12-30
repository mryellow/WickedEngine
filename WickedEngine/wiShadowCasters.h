#pragma once
#include "CommonInclude.h"
#include "wiMath.h"
#include "wiPrimitive.h"
#include "wiRectPacker.h"
#include "wiScene_Components.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>

// WEBridge (mygame docs/11028): which objects are drawn into a directional light's shadow cascades when every place that reads them is in
//	the camera's view, and the border that keeps the rain blocker's readers out of the neighbouring rectangle of the atlas.
//	Kept apart from wiRenderer.cpp so that mygame's ShadowCasterVerify tool calls the same functions the renderer does.
namespace wi::shadowcasters
{
	// A plane every box passes
	inline constexpr XMFLOAT4 pass_plane = XMFLOAT4(0, 0, 0, 1);

	inline wi::primitive::Frustum PassEverything()
	{
		wi::primitive::Frustum frustum;
		for (XMFLOAT4& plane : frustum.planes)
		{
			plane = pass_plane;
		}
		return frustum;
	}

	// How far a cascade's planes are moved outward (docs/11028 §2.1): what the shadow filter reaches, in texels, and what the rounding
	//	of floats can move a caster 93 km away, as a length.
	inline float SweptViewMargin(float texel_size, float light_radius)
	{
		return (4 + 8 * light_radius) * texel_size + 0.25f;
	}

	// The width of a texel of a cascade, from its orthographic projection
	inline float CascadeTexelSize(const XMMATRIX& projection, int resolution)
	{
		return 2.0f / (XMVectorGetX(projection.r[0]) * float(resolution));
	}

	// The camera's view swept toward a directional light (docs/11028 §2.1): a cone from the eye that holds every place in view and every
	//	point between it and the light. An object outside it shadows nothing in view.
	//	light_view	: the light's view matrix without translation. Its first two axes lie across the light's direction, and the shadow map is
	//					projected by them, so a plane made from them tests a caster by the map's own coordinates
	//	margin		: how far every plane is moved outward
	//	The planes are the sides of the view that the sweep never crosses, and one through each edge between such a side and another, along
	//	the light. That is five at most. The places left over pass everything. The camera must not be orthographic.
	inline wi::primitive::Frustum CreateSweptView(const wi::scene::CameraComponent& camera, const XMMATRIX& light_view, float margin)
	{
		assert(!camera.IsOrtho());

		// The axes are the columns of a view matrix:
		const XMMATRIX camera_axes = XMMatrixTranspose(XMLoadFloat4x4(&camera.View));
		const XMVECTOR forward = XMVectorSetW(camera_axes.r[2], 0);
		const XMVECTOR side_x = XMVectorSetW(camera_axes.r[0], 0) / camera.Projection._11; // the jitter is not in the scales
		const XMVECTOR side_y = XMVectorSetW(camera_axes.r[1], 0) / camera.Projection._22;
		const XMMATRIX light_axes = XMMatrixTranspose(light_view);
		const XMVECTOR light_x = XMVectorSetW(light_axes.r[0], 0);
		const XMVECTOR light_y = XMVectorSetW(light_axes.r[1], 0);
		const XMVECTOR to_light = -XMVectorSetW(light_axes.r[2], 0);

		const XMVECTOR corners[4] = { // in order around the view
			XMVector3Normalize(forward - side_x - side_y),
			XMVector3Normalize(forward + side_x - side_y),
			XMVector3Normalize(forward + side_x + side_y),
			XMVector3Normalize(forward - side_x + side_y),
		};

		wi::primitive::Frustum frustum = PassEverything();
		uint32_t count = 0;
		const XMVECTOR eye = XMLoadFloat3(&camera.Eye);
		const auto add_plane = [&](XMVECTOR normal) {
			assert(count < arraysize(frustum.planes));
			if (XMVectorGetX(XMVector3Dot(normal, forward)) < 0) // the middle of the view is inside
			{
				normal = -normal;
			}
			XMStoreFloat4(&frustum.planes[count++], XMVectorSetW(normal, margin - XMVectorGetX(XMVector3Dot(normal, eye))));
		};

		// Side i lies between corners i and i + 1:
		bool kept[4];
		for (int i = 0; i < 4; ++i)
		{
			XMVECTOR normal = XMVector3Normalize(XMVector3Cross(corners[i], corners[(i + 1) % 4]));
			if (XMVectorGetX(XMVector3Dot(normal, forward)) < 0)
			{
				normal = -normal;
			}
			kept[i] = XMVectorGetX(XMVector3Dot(normal, to_light)) >= 0;
			if (kept[i])
			{
				add_plane(normal);
			}
		}
		for (int i = 0; i < 4; ++i)
		{
			if (kept[i] == kept[(i + 3) % 4])
				continue;
			// The edge along corner i is where the swept view's outline passes from a side to the light's direction:
			const float across_x = XMVectorGetX(XMVector3Dot(corners[i], light_x));
			const float across_y = XMVectorGetX(XMVector3Dot(corners[i], light_y));
			const float across = std::sqrt(across_x * across_x + across_y * across_y);
			if (across < 0.01f)
				continue; // so near the light's own line that rounding would turn the plane: leaving it out only draws more
			add_plane(light_x * (across_y / across) - light_y * (across_x / across));
		}
		return frustum;
	}

	// Adds one shadow view to an object's mask and level of detail. One level serves the object in every view, the finest that any of
	//	them wants, so a view that only the swept view keeps the object out of still has its say.
	//	box					: the view's own culling volume
	//	receivers			: its swept view, or PassEverything()
	//	always_by_box		: the object is transparent somewhere. Then what lies beyond a place can tint it, so only the box is asked
	//	choose_lod			: the level of detail the view wants, called only for an object in the box
	template<typename F>
	inline void AddShadowView(uint32_t view, const wi::primitive::Frustum& box, const wi::primitive::Frustum& receivers, const wi::primitive::AABB& aabb, bool always_by_box, F&& choose_lod, uint16_t& camera_mask, uint8_t& shadow_lod)
	{
		if (!box.CheckBoxFast(aabb))
			return;
		shadow_lod = std::min(shadow_lod, uint8_t(choose_lod()));
		if (always_by_box || receivers.CheckBoxFast(aabb))
		{
			camera_mask |= 1 << view;
		}
	}

	// The rain blocker's rectangle of the shadow atlas, and the border around it that nothing draws into. Its readers reach at most 3
	//	texels past the rectangle: the far edge itself, an offset of two and the comparison filter.
	inline constexpr int rain_blocker_resolution = 128;
	inline constexpr int rain_blocker_border = 4;
	inline constexpr int rain_blocker_packed_size = rain_blocker_resolution + 2 * rain_blocker_border;

	// The rectangle within the packed one
	inline wi::rectpacker::Rect RainBlockerRect(wi::rectpacker::Rect packed)
	{
		packed.x += rain_blocker_border;
		packed.y += rain_blocker_border;
		packed.w = rain_blocker_resolution;
		packed.h = rain_blocker_resolution;
		return packed;
	}

	// This frame's and the last frame's place of the rain blocker in the atlas. A dry frame clears both, because by the next rain the
	//	place may be another light's. All readers skip a zero one.
	inline void UpdateRainBlockerMad(XMFLOAT4& mad, XMFLOAT4& mad_prev, bool raining, const wi::rectpacker::Rect& rect, uint32_t atlas_width, uint32_t atlas_height)
	{
		if (!raining)
		{
			mad = XMFLOAT4(0, 0, 0, 0);
			mad_prev = XMFLOAT4(0, 0, 0, 0);
			return;
		}
		mad_prev = mad;
		mad = XMFLOAT4(
			float(rect.w) / float(atlas_width),
			float(rect.h) / float(atlas_height),
			float(rect.x) / float(atlas_width),
			float(rect.y) / float(atlas_height)
		);
	}
}
