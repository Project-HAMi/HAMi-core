#if defined(__x86_64__)

    .text
    .globl dlsym
    .type dlsym, @function
dlsym:
    .cfi_startproc
    endbr64
    /* Keep the original return address on the stack while choosing. */
    pushq %rdi
    .cfi_adjust_cfa_offset 8
    pushq %rsi
    .cfi_adjust_cfa_offset 8
    subq $8, %rsp
    .cfi_adjust_cfa_offset 8
    call libvgpu_dlsym_choose  /* rax = hook, rdx = next */
    addq $8, %rsp
    .cfi_adjust_cfa_offset -8
    popq %rsi
    .cfi_adjust_cfa_offset -8
    popq %rdi
    .cfi_adjust_cfa_offset -8

    testq %rax, %rax
    jne .Lreturn_x86_64
    testq %rdx, %rdx
    je .Lreturn_x86_64
    jmp *%rdx

.Lreturn_x86_64:
    ret
    .cfi_endproc
    .size dlsym, .-dlsym

#elif defined(__aarch64__)

    .text
    .globl dlsym
    .type dlsym, %function
dlsym:
    .cfi_startproc
    .inst 0xd503245f  /* BTI c */
    /* Preserve the original arguments and link register across initialization. */
    stp x0, x1, [sp, #-32]!
    .cfi_adjust_cfa_offset 32
    str x30, [sp, #16]
    .cfi_offset x30, -16
    bl libvgpu_dlsym_choose  /* x0 = hook, x1 = next */
    mov x17, x0
    mov x16, x1
    ldr x30, [sp, #16]
    .cfi_restore x30
    ldp x0, x1, [sp], #32
    .cfi_adjust_cfa_offset -32

    cbnz x17, .Lreturn_aarch64
    cbz x16, .Lreturn_aarch64
    br x16

.Lreturn_aarch64:
    mov x0, x17
    ret
    .cfi_endproc
    .size dlsym, .-dlsym

#endif

    .section .note.GNU-stack,"",%progbits
