/*
 * PixelateFilter.cu
 *
 *  Block-average pixelation (mosaic) filter.
 */

#include "PixelateFilter.hpp"


/// Actual kernel of the pixelation filter.
// One thread per output pixel.  Each pixel determines which BLOCK x BLOCK
// mosaic cell it belongs to, computes the average colour over that cell
// (clamped at the image borders), and writes that average -- so every pixel
// in a cell ends up with the same averaged colour.
// @param[in]  inImg  input colour image pointer (BGR, 3 bytes/pixel)
// @param[out] outImg output colour image pointer (BGR, 3 bytes/pixel)
// @param[in]  w      width of image
// @param[in]  h      height of image
// @param[in]  block  edge length of one mosaic block in pixels
__global__ void pixelateKernel(const unsigned char *inImg, unsigned char *outImg,
		unsigned int w, unsigned int h, unsigned int block) {
	unsigned int x = blockIdx.x*blockDim.x + threadIdx.x;
	unsigned int y = blockIdx.y*blockDim.y + threadIdx.y;
	if(y<h) {
		if(x<w) {
			// top-left corner of the mosaic cell this pixel belongs to
			unsigned int bx = (x / block) * block;
			unsigned int by = (y / block) * block;
			// cell extent, clamped to the image bounds
			unsigned int ex = bx + block; if(ex > w) ex = w;
			unsigned int ey = by + block; if(ey > h) ey = h;

			// sum the colour channels over the whole cell
			unsigned int sumB = 0, sumG = 0, sumR = 0, count = 0;
			for(unsigned int yy = by; yy < ey; ++yy) {
				for(unsigned int xx = bx; xx < ex; ++xx) {
					unsigned int idx = xx + w*yy;
					sumB += inImg[3*idx];
					sumG += inImg[3*idx+1];
					sumR += inImg[3*idx+2];
					++count;
				}
			}

			// write the average colour to this pixel
			unsigned int idx = x + w*y;
			outImg[3*idx]   = (unsigned char)(sumB / count); /* blue  */
			outImg[3*idx+1] = (unsigned char)(sumG / count); /* green */
			outImg[3*idx+2] = (unsigned char)(sumR / count); /* red   */
		}
	}
}


__host__ void PixelateFilter::operator()(const unsigned char *input, unsigned char *output,
				const unsigned int w, const unsigned int h) {
	this->prepareBuffers(w,h);
	SAFE_CALL(cudaMemcpy(this->dInput,reinterpret_cast<const void*>(input),
				w*h*this->depthIn,cudaMemcpyHostToDevice));
	pixelateKernel<<<this->grid,this->threads>>>(dInput,dOutput,w,h,PIXELATE_BLOCK);
	SAFE_CALL(cudaMemcpy(reinterpret_cast<void*>(output),this->dOutput,
				w*h*this->depthOut,cudaMemcpyDeviceToHost));
	SAFE_CALL(cudaDeviceSynchronize());
}
