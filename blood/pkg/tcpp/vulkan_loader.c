/* The four functions of the Vulkan loader that ggml links to. ggml reaches the
 * rest through vkGetInstanceProcAddr, which it always calls first.
 *
 * Opening the system's loader on that first call keeps libvulkan out of the
 * binary's requirements: the app starts without Vulkan installed, and a run on
 * the CPU never loads it. */
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>

typedef void (*vk_function)(void);

static vk_function (*get_instance_proc)(void *, const char *);
static vk_function (*get_device_proc)(void *, const char *);
static void (*get_features)(void *, void *);
static void (*copy_buffer)(void *, uint64_t, uint64_t, uint32_t, const void *);

static void open_loader(void)
{
    void *loader = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (loader == NULL) {
        return;
    }
    *(void **)&get_device_proc = dlsym(loader, "vkGetDeviceProcAddr");
    *(void **)&get_features = dlsym(loader, "vkGetPhysicalDeviceFeatures2");
    *(void **)&copy_buffer = dlsym(loader, "vkCmdCopyBuffer");
    *(void **)&get_instance_proc = dlsym(loader, "vkGetInstanceProcAddr");
}

vk_function vkGetInstanceProcAddr(void *instance, const char *name)
{
    /* The first call runs alone, while ggml registers its backends. */
    if (get_instance_proc == NULL) {
        open_loader();
    }
    /* Without a loader ggml finds no function and leaves Vulkan out. */
    return get_instance_proc == NULL ? NULL : get_instance_proc(instance, name);
}

vk_function vkGetDeviceProcAddr(void *device, const char *name)
{
    return get_device_proc(device, name);
}

void vkGetPhysicalDeviceFeatures2(void *device, void *features)
{
    get_features(device, features);
}

void vkCmdCopyBuffer(void *commands, uint64_t from, uint64_t to, uint32_t count, const void *regions)
{
    copy_buffer(commands, from, to, count, regions);
}
