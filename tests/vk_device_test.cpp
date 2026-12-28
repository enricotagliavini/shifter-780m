#include "../src/vk.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int failures = 0;
#define CHECK(cond)                                                                    \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);    \
      ++failures;                                                                      \
    }                                                                                  \
  } while (0)

static VkPhysicalDeviceProperties make_device(const char *name, VkPhysicalDeviceType type) {
  VkPhysicalDeviceProperties p{};
  std::strncpy(p.deviceName, name, sizeof(p.deviceName) - 1);
  p.deviceType = type;
  return p;
}

static void expect_error(const std::vector<VkPhysicalDeviceProperties> &properties,
                         const std::string &device, const std::string &needle) {
  try {
    (void)vk::select_device(properties, device);
  } catch (const vk::Error &e) {
    CHECK(std::string(e.what()).find(needle) != std::string::npos);
    return;
  }
  CHECK(false);
}

int main() {
  const std::vector<VkPhysicalDeviceProperties> properties{
      make_device("CPU", VK_PHYSICAL_DEVICE_TYPE_CPU),
      make_device("Radeon 780M", VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU),
      make_device("Radeon RX 7600", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU),
  };
  CHECK(vk::select_device(properties, "") == 1);
  CHECK(vk::select_device(properties, "2") == 2);
  CHECK(vk::select_device(properties, "780m") == 1);
  CHECK(vk::select_device(properties, "radeon rx") == 2);
  expect_error(properties, "radeon", "ambiguous");
  expect_error(properties, "missing", "not found");
  expect_error(properties, "9", "out of range");

  const std::vector<VkPhysicalDeviceProperties> exact{
      make_device("radeon", VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU),
      make_device("Radeon Pro", VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU),
  };
  CHECK(vk::select_device(exact, "Radeon") == 0);

  const std::vector<VkPhysicalDeviceProperties> fallback{
      make_device("CPU", VK_PHYSICAL_DEVICE_TYPE_CPU),
      make_device("Virtual", VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU),
  };
  CHECK(vk::select_device(fallback, "") == 0);
  expect_error({}, "", "no Vulkan device");

  return failures ? 1 : 0;
}
