#ifndef WI_BOX_HF
#define WI_BOX_HF
#include "globals.hlsli"

// WEBridge (mygame docs/11032): a box subset. Its geometry is boxes of cells and not triangles: one 32-bit word a box and one
//	byte a cell, from which the shaders make the corners, the normal and the color. mygame's WEBridge/TerrainBoxes.h has the same
//	arithmetic in C++, with its tests; the two must agree.
//
//	A solid box's word is its first and last cell on each axis, 5 bits each: x, y, z of the first from bit 0, of the last from bit 15.
//	A flat box's is BOX_FLAT, its first a and b from bit 0, its last a and b from bit 10, and the face it looks to from bit 20.
//	Cells are counted on the application's axes, whose Z is the engine's negated. A face is -X, +X, -Y, +Y, -Z, +Z of those axes.
//	The object of such a mesh is only moved, never turned nor scaled.

static const uint BOX_FLAT = 1u << 30u;
static const float BOX_WIDENING = 1.0 / 64.0; // of a cell, on the sides and the bottom
static const float BOX_EDGE = 1.0 / 16.0; // of a cell, from a face's edge, where another box's surface can be at the same depth
static const uint BOX_TRIANGLES = 12u;

inline uint box_load_word(in ShaderGeometry geometry, uint box)
{
	return bindless_buffers_uint[NonUniformResourceIndex(descriptor_index(geometry.box_words))][box];
}

struct BoxExtent
{
	float3 lower;
	float3 upper;
};
// The box as it is drawn, in cells from the mesh's own corner:
inline BoxExtent box_extent(uint word, float width)
{
	BoxExtent extent;
	const uint4 c = uint4(word, word >> 5u, word >> 10u, word >> 15u) & 31u;
	if (word & BOX_FLAT)
	{
		const uint face = (word >> 20u) & 7u;
		const uint depth = face / 2u;
		const float plane = (face & 1u) ? 0 : width;
		extent.lower = float3(
			depth == 0 ? plane : float(c.x),
			depth == 1 ? plane : (depth == 0 ? float(c.x) : float(c.y)),
			depth == 2 ? plane : float(c.y)
		);
		extent.upper = float3(
			depth == 0 ? plane : float(c.z + 1),
			depth == 1 ? plane : (depth == 0 ? float(c.z + 1) : float(c.w + 1)),
			depth == 2 ? plane : float(c.w + 1)
		);
	}
	else
	{
		extent.lower = float3(c.xyz);
		extent.upper = float3((uint3(word >> 15u, word >> 20u, word >> 25u) & 31u) + 1u);
	}
	extent.lower -= BOX_WIDENING;
	extent.upper.xz += BOX_WIDENING; // the top stays where it is
	return extent;
}

inline float3 box_to_mesh(in ShaderGeometry geometry, float3 cells)
{
	return cells * geometry.GetBoxCellSize() * float3(1, 1, -1);
}
inline float3 box_from_world(in ShaderGeometry geometry, in ShaderMeshInstance inst, float3 P)
{
	const float3 corner = mul(inst.transform.GetMatrix(), float4(0, 0, 0, 1)).xyz;
	return (P - corner) * float3(1, 1, -1) / geometry.GetBoxCellSize();
}
inline float3 box_face_normal(in ShaderMeshInstance inst, uint face)
{
	const float side = (face & 1u) ? 1 : -1;
	const float3 normal = float3(face / 2u == 0, face / 2u == 1, -float(face / 2u == 2)) * side;
	return normalize(mul(inst.transformRaw.GetMatrixAdjoint(), normal));
}

// The eye is the view matrix's own: a shadow camera's position is the viewer's.
//	xyz: the eye and w: 1, or the direction toward it and 0 when it is orthographic, in cells
inline float4 box_eye(in ShaderGeometry geometry, in ShaderMeshInstance inst, in ShaderCamera camera)
{
	const float3x3 rotation = (float3x3)camera.view;
	if (camera.IsOrtho())
	{
		return float4(-rotation[2] * float3(1, 1, -1), 0);
	}
	const float3 translation = float3(camera.view[0][3], camera.view[1][3], camera.view[2][3]);
	return float4(box_from_world(geometry, inst, -mul(translation, rotation)), 1);
}

struct BoxVertex
{
	float3 position;	// in the mesh
	uint triangleID;	// of the subset; meant only at the first corner of a near face's triangle
	uint surfaceID;		// box_pack_surface's, likewise
};
// The box and its face in one word, never zero:
inline uint box_pack_surface(uint box, uint face)
{
	return (1u << 31u) | (face << 16u) | box;
}

// vertexID: 8 * box + corner. Bit d of the corner is set where it is on the far side of axis d. Corners 6, 5 and 3 each lie on one
//	near face alone, and lead that face's two triangles in the index buffer.
BoxVertex box_vertex(in ShaderGeometry geometry, in ShaderMeshInstance inst, in ShaderCamera camera, uint vertexID)
{
	const uint box = vertexID >> 3u;
	const uint corner = vertexID & 7u;
	const uint word = box_load_word(geometry, box);
	const float width = geometry.GetBoxWidth();
	const BoxExtent extent = box_extent(word, width);
	const float4 eye = box_eye(geometry, inst, camera);
	const bool3 near_upper = 2 * eye.xyz > (extent.lower + extent.upper) * eye.w;
	const bool3 far_side = bool3(corner & 1u, corner & 2u, corner & 4u);

	float3 cells;
	cells.x = near_upper.x != far_side.x ? extent.upper.x : extent.lower.x;
	cells.y = near_upper.y != far_side.y ? extent.upper.y : extent.lower.y;
	cells.z = near_upper.z != far_side.z ? extent.upper.z : extent.lower.z;

	// A flat box is drawn only from the side its face looks to, but for shadow maps. From behind, all its corners are one:
	if ((word & BOX_FLAT) && (camera.options & SHADERCAMERA_OPTION_SHADOWMAP) == 0)
	{
		const uint face = (word >> 20u) & 7u;
		const float plane = (face & 1u) ? 0 : width;
		const float ahead = eye[face / 2u] - plane * eye.w;
		if ((face & 1u) ? ahead <= 0 : ahead >= 0)
		{
			cells = extent.lower;
		}
	}

	// The maps' slope bias moves a steep face from the light by more than a flat one, so by a joint between boxes the buried face stands
	//	nearer to the light than the surface it ends in, and the surface is in its shadow: a dark line a texel wide. So all of the
	//	boxes are moved from the light together, on each axis by what that bias is for the face across it: no gap opens between them.
	if (camera.box_shadow_push > 0)
	{
		const float3 to_light = normalize(eye.xyz);
		cells -= sign(to_light) * sqrt(saturate(1 - to_light * to_light)) * (camera.box_shadow_push / geometry.GetBoxCellSize());
	}

	uint face = 0;
	if (corner == 6)
		face = 0 + near_upper.x;
	else if (corner == 5)
		face = 2 + near_upper.y;
	else if (corner == 3)
		face = 4 + near_upper.z;

	BoxVertex vertex;
	vertex.position = box_to_mesh(geometry, cells);
	vertex.triangleID = box * BOX_TRIANGLES + face * 2;
	vertex.surfaceID = box_pack_surface(box, face);
	return vertex;
}

// A box's twelve numbered triangles, 2 * face + t, whatever the view: the corners in the mesh, in outward order.
//	A flat box has no back: the back's two are one point.
inline void box_triangle(in ShaderGeometry geometry, uint word, uint triangleID, out float3 p0, out float3 p1, out float3 p2)
{
	const BoxExtent extent = box_extent(word, geometry.GetBoxWidth());
	const uint face = triangleID / 2u;
	const uint depth = face / 2u;
	const bool upper = face & 1u;
	const uint u = (depth + (upper ? 1u : 2u)) % 3u;
	const uint v = (depth + (upper ? 2u : 1u)) % 3u;
	const bool second = triangleID & 1u;

	float3 c0 = extent.lower;
	c0[depth] = upper ? extent.upper[depth] : extent.lower[depth];
	float3 c1 = c0;
	float3 c2 = c0;
	if ((word & BOX_FLAT) == 0 || face != (((word >> 20u) & 7u) ^ 1u))
	{
		c1[u] = extent.upper[u];
		c2[v] = extent.upper[v];
		if (second)
		{
			c1[v] = extent.upper[v];
		}
		else
		{
			c2[u] = extent.upper[u];
		}
	}
	p0 = box_to_mesh(geometry, c0);
	p1 = box_to_mesh(geometry, c1);
	p2 = box_to_mesh(geometry, c2);
}

inline uint box_load_byte(in ShaderGeometry geometry, uint index)
{
	return bindless_buffers_uint[NonUniformResourceIndex(descriptor_index(geometry.box_bytes))][index];
}
// The byte of what lies against a solid cell's face: the next cell's, 0 where it is open. At the mesh's boundary it is the boundary's
//	own, and the boundaries' bytes follow the cells': a layer of width * width for each of the six.
inline uint box_load_before(in ShaderGeometry geometry, uint3 cell, uint face, uint width)
{
	const uint axis = face / 2u;
	const bool upper = face & 1u;
	if (cell[axis] == (upper ? width - 1 : 0))
	{
		return box_load_byte(geometry, width * width * (width + face) + (axis == 0 ? cell.y : cell.x) + (axis == 2 ? cell.y : cell.z) * width);
	}
	cell[axis] += upper ? 1 : -1;
	return box_load_byte(geometry, cell.x + (cell.y + cell.z * width) * width);
}

// The color shown at a point of a drawn face, and the face shown there. On the face's own axis the cell is the box's cell behind the
//	face, and on the other two the box's nearest to the point.
//	Boxes overlap, so a face can go on inside its neighbor, and its edge then lies exactly in the neighbor's surface. The depth test
//	cannot tell the two apart there, and the pick would change with every shift of the camera under a pixel. So by such an edge a pixel
//	whose face has rock before it is shown as the surface it lies on. Only there: a boundary's byte can tell of rock that has since
//	been dug away, and the face behind it is then in plain view.
//	to_eye: a direction in the world. face: the drawn face, and then the shown one.
half4 box_surface(in ShaderGeometry geometry, in ShaderMeshInstance inst, uint word, float3 P, float3 to_eye, inout uint face)
{
	const float3 at = box_from_world(geometry, inst, P);
	const uint width = (uint)geometry.GetBoxWidth();
	const uint4 c = uint4(word, word >> 5u, word >> 10u, word >> 15u) & 31u;
	uint material;
	if (word & BOX_FLAT)
	{
		// The cell before a flat box is open: that is why it is there.
		const uint boundary = ((word >> 20u) & 7u) ^ 1u;
		const uint depth = boundary / 2u;
		const float2 ab = floor(float2(depth == 0 ? at.y : at.x, depth == 2 ? at.y : at.z));
		const uint2 cell = (uint2)clamp(ab, float2(c.xy), float2(c.zw));
		material = box_load_byte(geometry, width * width * (width + boundary) + cell.x + cell.y * width);
	}
	else
	{
		const uint3 first = c.xyz;
		const uint3 last = uint3(word >> 15u, word >> 20u, word >> 25u) & 31u;
		const uint depth = face / 2u;
		const bool upper = face & 1u;
		uint3 cell = (uint3)clamp(floor(at), float3(first), float3(last));
		cell[depth] = upper ? last[depth] : first[depth];

		[branch]
		if (box_load_before(geometry, cell, face, width) != 0)
		{
			// The rock's cell, or this one where the rock is in the next mesh:
			uint3 rock = cell;
			rock[depth] = (uint)clamp(int(cell[depth]) + (upper ? 1 : -1), 0, int(width) - 1);
			const bool3 toward = to_eye * float3(1, 1, -1) > 0;
			const float3 away = abs(at - (float3(cell) + float3(toward)));
			float nearest = BOX_EDGE;
			for (uint axis = 0; axis < 3; ++axis)
			{
				const uint surface = axis * 2u + (toward[axis] ? 1u : 0u);
				if (axis != depth && away[axis] < nearest && box_load_before(geometry, rock, surface, width) == 0)
				{
					nearest = away[axis];
					face = surface;
					cell = rock;
				}
			}
		}
		material = box_load_byte(geometry, cell.x + (cell.y + cell.z * width) * width);
	}
	return bindless_buffers_half4[NonUniformResourceIndex(descriptor_index(geometry.vb_col))][material];
}

#endif // WI_BOX_HF
