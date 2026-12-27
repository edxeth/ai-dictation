// What Blood 0.0.25 has no call for: moving standard output, and the memory of finished programs.
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/resource.h>
#include <unistd.h>

// Sends standard output to standard error and returns what restores it, or -1 when nothing changed.
int32_t lad_bench_divert_stdout(void) {
    fflush(stdout);
    // Close-on-exec, so that a program the engine starts does not hold the real output open.
    int saved = fcntl(STDOUT_FILENO, F_DUPFD_CLOEXEC, 3);
    if (saved < 0) return -1;
    if (dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
        close(saved);
        return -1;
    }
    return saved;
}

void lad_bench_restore_stdout(int32_t saved) {
    // C libraries buffer their output when it is not a terminal.
    fflush(stdout);
    if (saved < 0) return;
    dup2(saved, STDOUT_FILENO);
    close(saved);
}

// Peak resident bytes of the largest program that this process started and that has ended.
uint64_t lad_bench_finished_programs_peak(void) {
    struct rusage usage;
    if (getrusage(RUSAGE_CHILDREN, &usage) != 0) return 0;
#ifdef __APPLE__
    return (uint64_t)usage.ru_maxrss;
#else
    return (uint64_t)usage.ru_maxrss * 1024;
#endif
}
