#ifndef WI_CLUMP_HF
#define WI_CLUMP_HF
#include "globals.hlsli"

// WEBridge (mygame docs/11068): a clump subset. It draws things that stand in many places, each from the scene's one buffer of triangles and
//	none copied for a place. A clump is 64 triangles of one thing in one place, and is drawn as 192 vertices with no index buffer.
//	mygame's WEBridge/PlantClumps.h has the same arithmetic in C++, with its tests; the two must agree.
//
//	A clump's word: its place in the low 12 bits, and which 64 of the scene's triangles in the other 20.
//	A place, 4 words: where its foot is, x and z and then y, 16 bits each in 1/65536 of the mesh's edge, and above y how far a low corner
//		goes down, in the same unit; its turn in 8 bits, 1/256 of a turn, and its lean along x and along z in going up one, 12 bits each,
//		signed, 1/256; and the length of one step of a triangle's coordinates, a float.
//	A triangle, 8 words: nine signed 16-bit coordinates, x y z a corner with y up, and over the last a byte of how much of the sky's
//		light reaches it and a byte of how much light comes through it from behind, both of 255; then a word a corner, its normal, octahedral,
//		x in the low 12 bits and z in the next, under a byte of the triangle's color, red, green and blue, each the square root of its value.
//	A low corner is one at y 0. Coordinates are on the application's axes, whose Z is the engine's negated.
//	The object of such a mesh is only moved, never turned nor scaled.

static const uint CLUMP_TRIANGLES = 64u;
static const uint CLUMP_SURFACE = 1u << 30u; // with clump_light's second byte below it, what a vertex gives in the place of box_pack_surface()

struct ClumpPlacing
{
	float3 foot;
	float scale;
	float below;
	float2 turn; // sine and cosine
	float3 up; // where the thing's own vertical goes

	// The turn about the vertical, and then the one that takes the vertical to the lean, about the level line across it:
	inline float3 rotate(float3 v)
	{
		const float3 t = float3(v.x * turn.y + v.z * turn.x, v.y, v.z * turn.y - v.x * turn.x);
		const float across = (t.x * up.z - t.z * up.x) / (1 + up.y);
		return float3(t.x * up.y + t.y * up.x + up.z * across, t.y * up.y - t.x * up.x - t.z * up.z, t.z * up.y + t.y * up.z - up.x * across);
	}
	inline float3 place(int3 corner)
	{
		float3 v = float3(corner.x, corner.y, -corner.z) * scale;
		if (corner.y == 0)
		{
			v.y = -below;
		}
		return rotate(v) + foot;
	}
};

inline uint clump_load(in ShaderGeometry geometry, uint clump) // clump: of the subset's
{
	return bindless_buffers_uint[NonUniformResourceIndex(descriptor_index(geometry.box_words))][geometry.GetClumpFirst() + clump];
}
inline ClumpPlacing clump_placing(in ShaderGeometry geometry, uint clump_word)
{
	const uint4 place = bindless_buffers_uint4[NonUniformResourceIndex(descriptor_index(geometry.box_bytes))][clump_word & 0xFFFu];
	const float unit = geometry.GetClumpEdge() / 65536.0;
	ClumpPlacing placing;
	placing.foot = float3(place.x & 0xFFFFu, place.y & 0xFFFFu, -float(place.x >> 16u)) * unit;
	placing.below = (place.y >> 16u) * unit;
	placing.scale = asfloat(place.w);
	sincos((place.z & 0xFFu) * (2 * PI / 256.0), placing.turn.x, placing.turn.y);
	const float2 lean = float2(int(place.z << 12u) >> 20, int(place.z) >> 20) / 256.0;
	placing.up = float3(lean.x, 1, -lean.y) / sqrt(1 + dot(lean, lean));
	return placing;
}
// The four words of a triangle that hold its first nine halves but the last, or the other four:
inline uint4 clump_triangle_words(in ShaderGeometry geometry, uint clump_word, uint triangleID, uint part)
{
	return bindless_buffers_uint4[NonUniformResourceIndex(descriptor_index(geometry.vb_col))][((clump_word >> 12u) * CLUMP_TRIANGLES + triangleID) * 2u + part];
}
inline int clump_low(uint word) { return int(word << 16u) >> 16; }
inline int clump_high(uint word) { return int(word) >> 16; }
inline int3 clump_corner(uint4 words, uint last, uint corner)
{
	if (corner == 0)
		return int3(clump_low(words.x), clump_high(words.x), clump_low(words.y));
	if (corner == 1)
		return int3(clump_high(words.y), clump_low(words.z), clump_high(words.z));
	return int3(clump_low(words.w), clump_high(words.w), clump_low(last));
}
inline float3 clump_normal(uint word)
{
	const float2 f = float2(word & 0xFFFu, (word >> 12u) & 0xFFFu) / 4095.0 * 2 - 1;
	float3 n = float3(f.x, 1 - abs(f.x) - abs(f.y), f.y);
	if (n.y < 0)
	{
		n.xz = (1 - abs(n.zx)) * float2(n.x < 0 ? -1 : 1, n.z < 0 ? -1 : 1);
	}
	return normalize(float3(n.x, n.y, -n.z));
}
// How much of the sky's light reaches a triangle, and how much light comes through it, each of 255:
inline uint2 clump_light(uint word) { return uint2((word >> 16u) & 0xFFu, word >> 24u); }
inline half3 clump_color(uint3 words)
{
	const float3 root = float3(words >> 24u) / 255.0;
	return half3(root * root);
}

struct ClumpVertex
{
	float3 position; // in the mesh
	float3 normal;
	half3 color;
	uint2 light; // clump_light
};
// vertexID: 192 * clump + 3 * triangle + corner
ClumpVertex clump_vertex(in ShaderGeometry geometry, uint vertexID)
{
	const uint triangleID = vertexID / 3u;
	const uint corner = vertexID % 3u;
	const uint clump_word = clump_load(geometry, triangleID / CLUMP_TRIANGLES);
	const uint4 first = clump_triangle_words(geometry, clump_word, triangleID % CLUMP_TRIANGLES, 0);
	const uint4 second = clump_triangle_words(geometry, clump_word, triangleID % CLUMP_TRIANGLES, 1);
	const ClumpPlacing placing = clump_placing(geometry, clump_word);
	ClumpVertex vertex;
	vertex.position = placing.place(clump_corner(first, second.x, corner));
	vertex.normal = placing.rotate(clump_normal(second[corner + 1]));
	vertex.color = clump_color(second.yzw);
	vertex.light = clump_light(second.x);
	return vertex;
}

struct ClumpTriangle
{
	float3 positions[3]; // in the mesh
	float3 normals[3];
	half3 color;
	uint2 light;
};
ClumpTriangle clump_triangle(in ShaderGeometry geometry, uint primitiveIndex)
{
	const uint clump_word = clump_load(geometry, primitiveIndex / CLUMP_TRIANGLES);
	const uint4 first = clump_triangle_words(geometry, clump_word, primitiveIndex % CLUMP_TRIANGLES, 0);
	const uint4 second = clump_triangle_words(geometry, clump_word, primitiveIndex % CLUMP_TRIANGLES, 1);
	const ClumpPlacing placing = clump_placing(geometry, clump_word);
	ClumpTriangle t;
	for (uint corner = 0; corner < 3; ++corner)
	{
		t.positions[corner] = placing.place(clump_corner(first, second.x, corner));
		t.normals[corner] = placing.rotate(clump_normal(second[corner + 1]));
	}
	t.color = clump_color(second.yzw);
	t.light = clump_light(second.x);
	return t;
}

// A triangle is seen from both sides, and its winding says nothing. Its normals, which are smooth ones and need not be square to it, are
//	turned over where the eye is on the other side of the triangle than they are. across: square to the triangle, either way.
inline float3 clump_facing(float3 normal, float3 across, float3 to_eye)
{
	return dot(normal, across) * dot(to_eye, across) < 0 ? -normal : normal;
}

#endif // WI_CLUMP_HF
