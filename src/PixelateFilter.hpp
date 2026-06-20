/*
 * PixelateFilter.hpp
 *
 *  A block-average pixelation (mosaic) filter.
 *  Operates on the colour image (3 bytes/pixel in, 3 bytes/pixel out).
 *  Each BLOCK x BLOCK square of pixels is replaced by the average colour
 *  of that square, producing a smooth mosaic / "pixelated" look.
 */

#ifndef SRC_PIXELATEFILTER_HPP_
#define SRC_PIXELATEFILTER_HPP_

#include "ImageFilter.hpp"

/// edge length (in pixels) of one mosaic block -- change this to make the
/// pixelation coarser (larger) or finer (smaller).
constexpr unsigned int PIXELATE_BLOCK = 8;

/// This class represents a kernel used as a pixelation filter as a functor.
// It takes pointers to input and output (colour) images, plus width and
// height, and wraps the kernel launch -- same style as GreyFilter.
class PixelateFilter: public ImageFilter {
public:
	PixelateFilter(unsigned int dIn, unsigned int dOut):
		ImageFilter(dIn, dOut) {};
	void operator()(const unsigned char *input, unsigned char *output,
					const unsigned int w, const unsigned int h);
};

#endif /* SRC_PIXELATEFILTER_HPP_ */
