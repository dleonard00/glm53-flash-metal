CXX      := clang++
OBJCXX   := clang++
CXXFLAGS := -std=c++20 -O3 -mcpu=native -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -Inative -Isrc
OBJFLAGS := -std=c++20 -O3 -mcpu=native -fobjc-arc -Wall -Inative
LDFLAGS  := -framework Metal -framework Foundation -lpthread

BUILD    := build

.PHONY: all metallib clean

all: $(BUILD)/glm53-flash-test $(BUILD)/libglm53_flash_metal.dylib $(BUILD)/glm53-flash-http

$(BUILD):
	mkdir -p $(BUILD)

metallib: $(BUILD)/glm53_flash.metallib

$(BUILD)/glm53_flash.air: metal/kernels_glm53.metal metal/common.metal | $(BUILD)
	xcrun -sdk macosx metal -std=metal4.0 -O3 -Imetal -c metal/kernels_glm53.metal -o $@

$(BUILD)/prefill.air: metal/kernels_prefill.metal metal/common.metal | $(BUILD)
	xcrun -sdk macosx metal -std=metal4.0 -O3 -Imetal -c metal/kernels_prefill.metal -o $@

$(BUILD)/vision.air: metal/kernels_vision.metal metal/common.metal | $(BUILD)
	xcrun -sdk macosx metal -std=metal4.0 -O3 -Imetal -c metal/kernels_vision.metal -o $@

$(BUILD)/r3.air: metal/kernels_r3.metal metal/common.metal | $(BUILD)
	xcrun -sdk macosx metal -std=metal4.0 -O3 -Imetal -c metal/kernels_r3.metal -o $@

$(BUILD)/r4.air: metal/kernels_r4.metal metal/common.metal | $(BUILD)
	xcrun -sdk macosx metal -std=metal4.0 -O3 -Imetal -c metal/kernels_r4.metal -o $@

$(BUILD)/r5.air: metal/kernels_r5.metal metal/common.metal | $(BUILD)
	xcrun -sdk macosx metal -std=metal4.0 -O3 -Imetal -c metal/kernels_r5.metal -o $@

$(BUILD)/r6.air: metal/kernels_r6.metal metal/common.metal | $(BUILD)
	xcrun -sdk macosx metal -std=metal4.0 -O3 -Imetal -c metal/kernels_r6.metal -o $@

$(BUILD)/r7.air: metal/kernels_r7.metal metal/common.metal | $(BUILD)
	xcrun -sdk macosx metal -std=metal4.0 -O3 -Imetal -c metal/kernels_r7.metal -o $@

$(BUILD)/glm53_flash.metallib: $(BUILD)/glm53_flash.air $(BUILD)/prefill.air $(BUILD)/vision.air $(BUILD)/r3.air $(BUILD)/r4.air $(BUILD)/r5.air $(BUILD)/r6.air $(BUILD)/r7.air
	xcrun -sdk macosx metallib $^ -o $@

$(BUILD)/metal_bridge.o: native/metal_bridge.mm native/metal_bridge.h | $(BUILD)
	$(OBJCXX) $(OBJFLAGS) -c $< -o $@

$(BUILD)/glm53-flash-test: src/test_main.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp src/prefix_cache.hpp src/sampler.hpp $(BUILD)/metal_bridge.o | $(BUILD)
	$(CXX) $(CXXFLAGS) src/test_main.cpp $(BUILD)/metal_bridge.o -o $@ $(LDFLAGS)

$(BUILD)/libglm53_flash_metal.dylib: src/c_api.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp src/prefix_cache.hpp src/sampler.hpp $(BUILD)/metal_bridge.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -shared -fPIC src/c_api.cpp $(BUILD)/metal_bridge.o -o $@ $(LDFLAGS)

$(BUILD)/glm53-flash-http: src/http_server.cpp src/bpe_detok.hpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp src/prefix_cache.hpp src/sampler.hpp $(BUILD)/metal_bridge.o | $(BUILD)
	$(CXX) $(CXXFLAGS) src/http_server.cpp $(BUILD)/metal_bridge.o -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD)
