// Thin Metal runtime for buer-image: device, metallib, pipelines, buffers, one command buffer at
// a time with a serial compute encoder. The model graphs live in Rust and call these through a
// C ABI; everything here is plain resource plumbing.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string.h>
#include <stdint.h>

struct Ctx {
  id<MTLDevice> dev;
  id<MTLCommandQueue> q;
  id<MTLLibrary> lib;
  NSMutableDictionary<NSString*, id<MTLComputePipelineState>>* pipes;
  id<MTLCommandBuffer> cb;
  id<MTLComputeCommandEncoder> enc;
  double last_gpu_ms;
};

static void set_err(char* err, size_t n, NSString* s) {
  if (err && n) { strncpy(err, s ? s.UTF8String : "unknown error", n - 1); err[n - 1] = 0; }
}

extern "C" {

void* bim_init(const void* lib_bytes, size_t len, char* err, size_t errlen) {
  @autoreleasepool {
    Ctx* c = new Ctx();
    c->dev = MTLCreateSystemDefaultDevice();
    if (!c->dev) { set_err(err, errlen, @"no Metal device"); delete c; return nullptr; }
    c->q = [c->dev newCommandQueue];
    dispatch_data_t d = dispatch_data_create(lib_bytes, len, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NSError* e = nil;
    c->lib = [c->dev newLibraryWithData:d error:&e];
    if (!c->lib) { set_err(err, errlen, e.localizedDescription); delete c; return nullptr; }
    c->pipes = [NSMutableDictionary new];
    return c;
  }
}

const char* bim_device_name(void* ctx) { return ((Ctx*)ctx)->dev.name.UTF8String; }

void* bim_pipeline(void* ctx, const char* name, char* err, size_t errlen) {
  @autoreleasepool {
    Ctx* c = (Ctx*)ctx;
    NSString* n = [NSString stringWithUTF8String:name];
    id<MTLComputePipelineState> p = c->pipes[n];
    if (p) return (__bridge void*)p;
    id<MTLFunction> f = [c->lib newFunctionWithName:n];
    if (!f) { set_err(err, errlen, [NSString stringWithFormat:@"no kernel %@", n]); return nullptr; }
    NSError* e = nil;
    p = [c->dev newComputePipelineStateWithFunction:f error:&e];
    if (!p) { set_err(err, errlen, e.localizedDescription); return nullptr; }
    c->pipes[n] = p;
    return (__bridge void*)p;
  }
}

unsigned bim_pipeline_max_threads(void* pipe) { return (unsigned)((__bridge id<MTLComputePipelineState>)pipe).maxTotalThreadsPerThreadgroup; }

void* bim_buffer(void* ctx, size_t bytes) {
  Ctx* c = (Ctx*)ctx;
  id<MTLBuffer> b = [c->dev newBufferWithLength:(bytes ? bytes : 16) options:MTLResourceStorageModeShared];
  return b ? (__bridge_retained void*)b : nullptr;
}

/// Wrap page-aligned memory (an mmap of a weight file) without copying.
void* bim_buffer_wrap(void* ctx, void* ptr, size_t bytes) {
  Ctx* c = (Ctx*)ctx;
  id<MTLBuffer> b = [c->dev newBufferWithBytesNoCopy:ptr length:bytes options:MTLResourceStorageModeShared deallocator:nil];
  return b ? (__bridge_retained void*)b : nullptr;
}

void* bim_contents(void* buf) { return ((__bridge id<MTLBuffer>)buf).contents; }
size_t bim_length(void* buf) { return ((__bridge id<MTLBuffer>)buf).length; }
void bim_buffer_free(void* buf) { if (buf) CFRelease(buf); }

// The command buffer and encoder are autoreleased objects. Callers are Rust threads with no
// autorelease pool, so without these local pools every command buffer, and every buffer it
// retained, would stay alive until the process exits.
void bim_begin(void* ctx) {
  @autoreleasepool {
    Ctx* c = (Ctx*)ctx;
    c->cb = [c->q commandBuffer];
    c->enc = [c->cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
  }
}

/// One dispatch: buffers at indices 0..nbuf-1 (with byte offsets), optional constant bytes at
/// index `bytes_index`, threadgroup memory at index 0 if tgmem > 0.
void bim_dispatch(void* ctx, void* pipe, void* const* bufs, const size_t* offs, int nbuf,
                  const void* bytes, size_t nbytes, int bytes_index,
                  const unsigned* grid, const unsigned* tg, unsigned tgmem) {
  Ctx* c = (Ctx*)ctx;
  id<MTLComputeCommandEncoder> e = c->enc;
  [e setComputePipelineState:(__bridge id<MTLComputePipelineState>)pipe];
  for (int i = 0; i < nbuf; i++)
    if (bufs[i]) [e setBuffer:(__bridge id<MTLBuffer>)bufs[i] offset:offs[i] atIndex:i];
  if (bytes && nbytes) [e setBytes:bytes length:nbytes atIndex:bytes_index];
  if (tgmem) [e setThreadgroupMemoryLength:tgmem atIndex:0];
  [e dispatchThreadgroups:MTLSizeMake(grid[0], grid[1], grid[2]) threadsPerThreadgroup:MTLSizeMake(tg[0], tg[1], tg[2])];
}

/// Finish the command buffer and wait. Returns 0, or 1 with the error text.
int bim_commit_wait(void* ctx, char* err, size_t errlen) {
  @autoreleasepool {
    Ctx* c = (Ctx*)ctx;
    [c->enc endEncoding];
    [c->cb commit];
    [c->cb waitUntilCompleted];
    c->last_gpu_ms = (c->cb.GPUEndTime - c->cb.GPUStartTime) * 1000.0;
    int rc = 0;
    if (c->cb.error) { set_err(err, errlen, c->cb.error.localizedDescription); rc = 1; }
    c->enc = nil;
    c->cb = nil;
    return rc;
  }
}

double bim_last_gpu_ms(void* ctx) { return ((Ctx*)ctx)->last_gpu_ms; }

}

// ---- image decoding (ImageIO): any format macOS reads → straight-alpha RGBA8, plus the EXIF
// orientation (1–8) for the caller to apply. Pixels are drawn in the image's own RGB color
// space when it has one (no color conversion, like PIL), otherwise in sRGB.
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#include <stdlib.h>

extern "C" int bim_image_load(const char* path, uint8_t** out, uint32_t* w, uint32_t* h, uint32_t* orient, char* err, size_t errlen) {
  @autoreleasepool {
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (!src) { set_err(err, errlen, @"cannot open the image"); return -1; }
    *orient = 1;
    CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr);
    if (props) {
      CFNumberRef o = (CFNumberRef)CFDictionaryGetValue(props, kCGImagePropertyOrientation);
      int v = 1;
      if (o && CFNumberGetValue(o, kCFNumberIntType, &v) && v >= 1 && v <= 8) *orient = (uint32_t)v;
      CFRelease(props);
    }
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!img) { set_err(err, errlen, @"not an image macOS can decode"); return -1; }
    size_t iw = CGImageGetWidth(img), ih = CGImageGetHeight(img);
    uint8_t* px = (uint8_t*)calloc(iw * ih * 4, 1);
    CGColorSpaceRef own = CGImageGetColorSpace(img);
    bool rgb = own && CGColorSpaceGetModel(own) == kCGColorSpaceModelRGB;
    CGColorSpaceRef cs = rgb ? CGColorSpaceRetain(own) : CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(px, iw, ih, 8, iw * 4, cs, kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
    if (!ctx && rgb) {
      CGColorSpaceRelease(cs);
      cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
      ctx = CGBitmapContextCreate(px, iw, ih, 8, iw * 4, cs, kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
    }
    CGColorSpaceRelease(cs);
    if (!ctx) { CGImageRelease(img); free(px); set_err(err, errlen, @"cannot draw the image"); return -1; }
    CGContextSetBlendMode(ctx, kCGBlendModeCopy);
    CGContextDrawImage(ctx, CGRectMake(0, 0, iw, ih), img);
    CGContextRelease(ctx);
    CGImageRelease(img);
    for (size_t i = 0; i < iw * ih; ++i) {  // un-premultiply
      uint8_t* p = px + i * 4;
      uint32_t a = p[3];
      if (a != 0 && a != 255)
        for (int k = 0; k < 3; ++k) p[k] = (uint8_t)(((uint32_t)p[k] * 255 + a / 2) / a > 255 ? 255 : ((uint32_t)p[k] * 255 + a / 2) / a);
    }
    *out = px; *w = (uint32_t)iw; *h = (uint32_t)ih;
    return 0;
  }
}

extern "C" void bim_image_free(uint8_t* p) { free(p); }
