#ifndef _GNU_SOURCE
#define _GNU_SOURCE  /* dladdr */
#endif
#include <dlfcn.h>
#include <link.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "vulkan/budget.h"
#include "vulkan/reclaim.h"

struct in_main_arg {
    uintptr_t addr;
    int found;
};

/* dl_iterate_phdr reports the main program first: is arg->addr inside one
 * of its loadable segments? Works for PIE and non-PIE programs alike. */
static int addr_in_main_program(struct dl_phdr_info *info, size_t size, void *arg) {
    (void)size;
    struct in_main_arg *a = arg;
    for (int i = 0; i < info->dlpi_phnum; i++) {
        const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
        if (ph->p_type != PT_LOAD) continue;
        uintptr_t lo = (uintptr_t)info->dlpi_addr + (uintptr_t)ph->p_vaddr;
        if (a->addr >= lo && a->addr < lo + (uintptr_t)ph->p_memsz) a->found = 1;
    }
    return 1;
}

int hami_vk_register_reclaim(void (*hook)(void)) {
    /* HAMi-core keeps calling the hook after a Vulkan instance is gone, so
     * the library that holds it must stay mapped for the life of the
     * process. One linked into the program itself is never unloaded. */
    struct in_main_arg in_main = { (uintptr_t)hook, 0 };
    dl_iterate_phdr(addr_in_main_program, &in_main);
    if (!in_main.found) {
        Dl_info info;
        if (dladdr((void *)hook, &info) == 0 || !info.dli_fname ||
            !dlopen(info.dli_fname, RTLD_NOW | RTLD_NOLOAD | RTLD_NODELETE)) {
            if (getenv("HAMI_VK_TRACE")) {
                fprintf(stderr, "HAMI_VK_TRACE: cannot pin the layer library, no reclaim hook yet\n");
            }
            return -1;
        }
    }
    hami_budget_set_reclaim_hook(hook);
    return 0;
}
