/* Linux x86-64 self-extractor. Payload is a reproducible tar.gz. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
__asm__(".section .rodata\n.balign 16\npayload:\n.incbin \"payload.tar.gz\"\nend_payload:\n.previous\n");
extern const unsigned char payload[],end_payload[];
static void fail(const char *msg) { perror(msg); exit(1); }
static void run(char *const cmd[]) {
    pid_t pid=fork();
    if (pid<0) fail("fork");
    if (!pid) {execv(cmd[0],cmd); fail(cmd[0]);}
    int st;
    while (waitpid(pid,&st,0)<0) if (errno!=EINTR) fail("waitpid");
    if (!WIFEXITED(st)||WEXITSTATUS(st)) {fprintf(stderr,"H25: %s failed\n",cmd[0]); exit(1);}
}
int main(int argc,char **argv) {
    if (argc>3 || (argc>1 && strcmp(argv[1],"--extract") && strcmp(argv[1],"--install"))) {
        puts("Turimper H25 • Linux x86-64 • SM75 TP2\n"
             "--extract [NEW_DIR]   offline, verify and unpack engine and tools\n"
             "--install [NEW_DIR]   download pinned Docker image and model weights, pack on GPU and check\n"
             "No arguments: offline extraction to ./turimper-h25. No daemon is started.");
        return argc==2 && !strcmp(argv[1],"--help") ? 0:2;
    }
    const char *dst=argc==3?argv[2]:"turimper-h25";
    umask(0077);
    if (mkdir(dst,0700)<0 || chdir(dst)<0) fail(dst);
    FILE *f=fopen(".payload","wbx");
    if (!f || fwrite(payload,1,end_payload-payload,f)!=(size_t)(end_payload-payload) || fclose(f)) fail("payload");
    f=fopen(".lock","wx");
    if (!f || fputs(DIGEST "  .payload\n",f)<0 || fclose(f)) fail("lock");
    unsetenv("TAR_OPTIONS"); unsetenv("GZIP");
    run((char *const[]){"/usr/bin/sha256sum","-c",".lock",NULL});
    run((char *const[]){"/usr/bin/tar","--no-same-owner","-xzf",".payload",NULL});
    unlink(".payload"); unlink(".lock");
    run((char *const[]){"/usr/bin/sha256sum","--quiet","-c","SHA256SUMS",NULL});
    printf("H25 files verified in %s. Run ./h25 setup or ./h25 check inside this directory.\n",dst);
    fflush(stdout);
    if (argc>1 && !strcmp(argv[1],"--install")) {execl("./h25","./h25","setup",(char*)NULL);fail("setup");}
    return 0;
}
