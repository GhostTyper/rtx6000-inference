#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64

#include "stripe_store.h"

#include <assert.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>

#define STRIPE_ID_BYTES 65
#define STRIPE_NAME_BYTES (STRIPE_ID_BYTES + 2)

typedef struct
{
    uint64_t blocks, inodes;
} StripeSpace;

struct StripeEntry
{
    StripeEntry *bucket_next, *older, *newer;
    StripeEntry *cache_older, *cache_newer, *pending, *reclaim_next;
    char id[STRIPE_ID_BYTES];
    uint64_t size, cache_used;
    double cache_hits, cache_rank;
    struct timespec used;
    struct timespec retry_at;
    unsigned char *data;
    unsigned readers;
    int persist_error;
    atomic_bool cancelled;
    bool committed, visible, removed, warming, disk_claimed, age_dirty, reported;
};

struct StripeStore
{
    StripeEntry **buckets, *oldest, *newest;
    StripeEntry *cache_oldest, *cache_newest, *pending_first, *pending_last, *writer_active;
    size_t bucket_count, entry_count;
    uint64_t cache_limit, cache_bytes, page_size;
    uint64_t block_size[2];
    uint64_t space_generation;
    StripeSpace pending_space[2];
    struct timespec drain_deadline;
    int directory[2];
    dev_t device[2];
    unsigned waiting_uploads, waiting_readers;
    bool shared_device, writer_started, stopping, drain_failed;
    atomic_bool failed;
    pthread_mutex_t mutex, disk_mutex;
    pthread_cond_t changed;
    pthread_t writer;
};

typedef struct
{
    int directory[2];
    int part[2];
    int manifest;
} StripeFiles;

static const unsigned char manifest_magic[8] = {'R', 'T', 'X', 'D', 'B', '1', '\r', '\n'};
static const unsigned char pair_magic[8] = {'R', 'T', 'X', 'P', 'A', 'I', 'R', '1'};
static const char hex_digits[] = "0123456789abcdef";

bool stripe_valid_id(const char *id)
{
    size_t length = strspn(id, hex_digits);
    return (length == 32 || length == 64) && id[length] == '\0';
}

static bool stripe_write_all(int fd, const void *data, size_t size)
{
    const unsigned char *cursor = data;
    while (size != 0)
    {
        ssize_t written = write(fd, cursor, size);
        if (written < 0 && errno == EINTR) continue;
        if (written == 0) errno = EIO;
        if (written <= 0) return false;
        cursor += written;
        size -= (size_t)written;
    }
    return true;
}

static bool stripe_read_all(int fd, void *data, size_t size)
{
    unsigned char *cursor = data;
    while (size != 0)
    {
        ssize_t count = read(fd, cursor, size);
        if (count < 0 && errno == EINTR) continue;
        if (count == 0) errno = EIO;
        if (count <= 0) return false;
        cursor += count;
        size -= (size_t)count;
    }
    return true;
}

static void stripe_sizes(uint64_t size, uint64_t parts[2])
{
    uint64_t tail = size % (2u * RTX_STRIPE_BYTES);
    parts[0] = size / (2u * RTX_STRIPE_BYTES) * RTX_STRIPE_BYTES + (tail < RTX_STRIPE_BYTES ? tail : RTX_STRIPE_BYTES);
    parts[1] = size - parts[0];
}

static void stripe_name(char name[STRIPE_NAME_BYTES], const char *id, char kind)
{
    size_t length = strlen(id);
    memcpy(name, id, length);
    name[length] = '.';
    name[length + 1] = kind;
    name[length + 2] = '\0';
}

static char stripe_filename(const char *name, char id[STRIPE_ID_BYTES])
{
    size_t length = strspn(name, hex_digits);
    if ((length != 32 && length != 64) || name[length] != '.' || name[length + 1] == '\0' ||
        strchr("01mc", name[length + 1]) == NULL || name[length + 2] != '\0')
        return '\0';
    memcpy(id, name, length);
    id[length] = '\0';
    return name[length + 1];
}

static size_t stripe_hash(const char *id, size_t count)
{
    uint64_t hash = UINT64_C(0xcbf29ce484222325);
    for (const unsigned char *byte = (const unsigned char *)id; *byte != '\0'; ++byte)
        hash = (hash ^ *byte) * UINT64_C(0x100000001b3);
    return (size_t)hash & (count - 1);
}

static StripeEntry *stripe_lookup(StripeStore *store, const char *id)
{
    for (StripeEntry *entry = store->buckets[stripe_hash(id, store->bucket_count)]; entry != NULL; entry = entry->bucket_next)
        if (strcmp(entry->id, id) == 0) return entry;
    return NULL;
}

static void stripe_insert(StripeStore *store, StripeEntry *entry)
{
    if (store->entry_count >= store->bucket_count && store->bucket_count <= SIZE_MAX / 2 / sizeof(*store->buckets))
    {
        size_t count = store->bucket_count * 2;
        StripeEntry **buckets = calloc(count, sizeof(*buckets));
        if (buckets != NULL)
        {
            for (size_t i = 0; i < store->bucket_count; ++i)
                for (StripeEntry *item = store->buckets[i]; item != NULL;)
                {
                    StripeEntry *next = item->bucket_next;
                    size_t at = stripe_hash(item->id, count);
                    item->bucket_next = buckets[at];
                    buckets[at] = item;
                    item = next;
                }
            free(store->buckets);
            store->buckets = buckets;
            store->bucket_count = count;
        }
    }
    size_t at = stripe_hash(entry->id, store->bucket_count);
    entry->bucket_next = store->buckets[at];
    store->buckets[at] = entry;
    ++store->entry_count;
}

static void stripe_unlink_lru(StripeStore *store, StripeEntry *entry)
{
    if (entry->older != NULL) entry->older->newer = entry->newer;
    else store->oldest = entry->newer;
    if (entry->newer != NULL) entry->newer->older = entry->older;
    else store->newest = entry->older;
}

static void stripe_link_newest(StripeStore *store, StripeEntry *entry)
{
    entry->older = store->newest;
    entry->newer = NULL;
    if (store->newest != NULL) store->newest->newer = entry;
    else store->oldest = entry;
    store->newest = entry;
}

static uint64_t stripe_cache_charge(const StripeStore *store, uint64_t size)
{
    uint64_t pages = size == 0 ? 1 : (size - 1) / store->page_size + 1;
    return pages * store->page_size + sizeof(StripeEntry);
}

static void stripe_cache_unlink(StripeStore *store, StripeEntry *entry)
{
    if (entry->cache_older != NULL) entry->cache_older->cache_newer = entry->cache_newer;
    else store->cache_oldest = entry->cache_newer;
    if (entry->cache_newer != NULL) entry->cache_newer->cache_older = entry->cache_older;
    else store->cache_newest = entry->cache_older;
    entry->cache_older = entry->cache_newer = NULL;
}

static uint64_t stripe_now_ms(void)
{
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return (uint64_t)time.tv_sec * 1000 + (uint64_t)time.tv_nsec / 1000000;
}

static double stripe_cache_heat(const StripeEntry *entry, uint64_t now)
{
    return entry->cache_hits == 0 ? 0 : entry->cache_hits * exp2(-(double)(now - entry->cache_used) / 86400000.0);
}

static void stripe_cache_hit(StripeEntry *entry)
{
    uint64_t now = stripe_now_ms();
    double hits = stripe_cache_heat(entry, now) + 1;
    entry->cache_hits = hits < 255 ? hits : 255;
    entry->cache_used = now;
    /* Logarithms express every entry at the same reference time, so ranking
     * does not have to decay each candidate repeatedly during reclamation. */
    entry->cache_rank = log2(entry->cache_hits) + (double)now / 86400000.0;
}

static void stripe_cache_touch(StripeStore *store, StripeEntry *entry)
{
    if (store->cache_newest == entry) return;
    if (entry->cache_newer != NULL) stripe_cache_unlink(store, entry);
    entry->cache_older = store->cache_newest;
    if (store->cache_newest != NULL) store->cache_newest->cache_newer = entry;
    else store->cache_oldest = entry;
    store->cache_newest = entry;
}

static void stripe_cache_release(StripeStore *store, StripeEntry *entry)
{
    if (entry->data == NULL) return;
    if (entry == store->cache_newest || entry->cache_newer != NULL) stripe_cache_unlink(store, entry);
    munmap(entry->data, entry->size == 0 ? 1 : (size_t)entry->size);
    entry->data = NULL;
    store->cache_bytes -= stripe_cache_charge(store, entry->size);
    pthread_cond_broadcast(&store->changed);
}

static StripeEntry *stripe_cache_sort(StripeEntry *first)
{
    if (first->reclaim_next == NULL) return first;
    StripeEntry *middle = first, *fast = first->reclaim_next;
    while (fast != NULL && fast->reclaim_next != NULL)
    {
        middle = middle->reclaim_next;
        fast = fast->reclaim_next->reclaim_next;
    }
    StripeEntry *second = middle->reclaim_next;
    middle->reclaim_next = NULL;
    first = stripe_cache_sort(first);
    second = stripe_cache_sort(second);

    StripeEntry *sorted, **next = &sorted;
    while (first != NULL && second != NULL)
    {
        StripeEntry **source = first->cache_rank <= second->cache_rank ? &first : &second;
        *next = *source;
        *source = (*source)->reclaim_next;
        next = &(*next)->reclaim_next;
    }
    *next = first != NULL ? first : second;
    return sorted;
}

static bool stripe_cache_reserve(StripeStore *store, StripeEntry *entry, bool optional)
{
    uint64_t charge = stripe_cache_charge(store, entry->size);
    if (charge > store->cache_limit) return false;
    uint64_t capacity = store->cache_limit - store->cache_bytes;
    StripeEntry *victims = NULL;
    if (capacity < charge)
    {
        /* Only visible entries are eligible. An in-progress disk eviction
         * owns the reclaim links of its already-hidden entries. */
        StripeEntry *coldest = NULL, **next = &victims;
        uint64_t deficit = charge - capacity;
        for (StripeEntry *victim = store->cache_oldest; victim != NULL; victim = victim->cache_newer)
            if (victim->committed && victim->visible && victim->readers == 0 &&
                (!optional || (entry->cache_hits != 0 && victim->cache_rank <= entry->cache_rank)))
            {
                capacity += stripe_cache_charge(store, victim->size);
                if (coldest == NULL || victim->cache_rank < coldest->cache_rank) coldest = victim;
                *next = victim;
                next = &victim->reclaim_next;
            }
        if (capacity < charge) return false;
        assert(coldest != NULL);
        *next = NULL;
        if (stripe_cache_charge(store, coldest->size) >= deficit)
        {
            victims = coldest;
            coldest->reclaim_next = NULL;
        }
        else victims = stripe_cache_sort(victims);
    }

    entry->data = mmap(NULL, entry->size == 0 ? 1 : (size_t)entry->size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (entry->data == MAP_FAILED)
    {
        entry->data = NULL;
        return false;
    }
    while (charge > store->cache_limit - store->cache_bytes)
    {
        assert(victims != NULL);
        StripeEntry *next = victims->reclaim_next;
        stripe_cache_release(store, victims);
        victims = next;
    }
    store->cache_bytes += charge;
    return true;
}

static void stripe_dispose(StripeStore *store, StripeEntry *entry)
{
    assert(entry->readers == 0);
    stripe_cache_release(store, entry);
    free(entry);
}

static void stripe_unpin(StripeStore *store, StripeEntry *entry)
{
    assert(entry->readers != 0);
    if (--entry->readers == 0)
    {
        if (entry->removed) stripe_dispose(store, entry);
        else pthread_cond_broadcast(&store->changed);
    }
}

static void stripe_pending_claim(StripeStore *store, StripeEntry *entry, bool add);

static void stripe_remove(StripeStore *store, StripeEntry *entry)
{
    StripeEntry **at = &store->buckets[stripe_hash(entry->id, store->bucket_count)];
    while (*at != entry) at = &(*at)->bucket_next;
    *at = entry->bucket_next;
    --store->entry_count;
    if (entry->committed) stripe_unlink_lru(store, entry);
    if (entry->disk_claimed) stripe_pending_claim(store, entry, false);
    entry->removed = true;
    if (entry->readers == 0) stripe_dispose(store, entry);
}

static int stripe_open_shard(const StripeStore *store, size_t root, const char *name)
{
    int fd = openat(store->directory[root], name, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return -1;

    struct stat info;
    if (fstat(fd, &info) == 0)
    {
        if (info.st_uid == geteuid() && (info.st_mode & 0077) == 0 && info.st_dev == store->device[root]) return fd;
        errno = EINVAL;
    }
    int error = errno;
    close(fd);
    errno = error;
    return -1;
}

static void stripe_close_shards(const int directories[2])
{
    int error = errno;
    for (size_t i = 0; i < 2; ++i)
        if (directories[i] >= 0) close(directories[i]);
    errno = error;
}

static bool stripe_open_shards(const StripeStore *store, const char *prefix, int directories[2], bool allow_missing)
{
    char name[3] = {prefix[0], prefix[1], '\0'};
    directories[0] = directories[1] = -1;
    for (size_t i = 0; i < 2; ++i)
    {
        directories[i] = stripe_open_shard(store, i, name);
        if (directories[i] < 0 && (!allow_missing || errno != ENOENT))
        {
            stripe_close_shards(directories);
            directories[0] = directories[1] = -1;
            return false;
        }
    }
    return true;
}

static bool stripe_private_file(const struct stat *info)
{
    return S_ISREG(info->st_mode) && info->st_uid == geteuid() && (info->st_mode & 0077) == 0 && info->st_nlink == 1;
}

static int stripe_open_part(int directory, const char *id, char kind, uint64_t size)
{
    if (directory < 0)
    {
        errno = ENOENT;
        return -1;
    }
    char name[STRIPE_NAME_BYTES];
    stripe_name(name, id, kind);
    int fd = openat(directory, name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return -1;

    struct stat info;
    if (fstat(fd, &info) == 0 && stripe_private_file(&info) && (uint64_t)info.st_size == size) return fd;
    close(fd);
    errno = EIO;
    return -1;
}

static bool stripe_open_parts(const int directories[2], const char *id, uint64_t size, int parts[2])
{
    uint64_t sizes[2];
    stripe_sizes(size, sizes);
    parts[0] = stripe_open_part(directories[0], id, '0', sizes[0]);
    if (parts[0] < 0) return false;
    parts[1] = stripe_open_part(directories[1], id, '1', sizes[1]);
    if (parts[1] >= 0) return true;
    int error = errno;
    close(parts[0]);
    errno = error;
    return false;
}

static bool stripe_open_entry_parts(StripeStore *store, const StripeEntry *entry, int parts[2])
{
    int directories[2];
    bool valid = stripe_open_shards(store, entry->id, directories, false) &&
        stripe_open_parts(directories, entry->id, entry->size, parts);
    stripe_close_shards(directories);
    return valid;
}

static bool stripe_read_manifest(const int directories[2], StripeEntry *entry)
{
    char name[STRIPE_NAME_BYTES];
    stripe_name(name, entry->id, 'c');
    int fd = openat(directories[0], name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return false;

    unsigned char bytes[16];
    struct stat info;
    bool valid = fstat(fd, &info) == 0 && stripe_private_file(&info) && info.st_size == sizeof(bytes) &&
        stripe_read_all(fd, bytes, sizeof(bytes)) && memcmp(bytes, manifest_magic, sizeof(manifest_magic)) == 0;
    close(fd);
    if (!valid)
    {
        errno = EIO;
        return false;
    }

    entry->size = 0;
    for (size_t i = 0; i < 8; ++i)
        entry->size |= (uint64_t)bytes[8 + i] << (8 * i);
    if (entry->size > INT64_MAX)
    {
        errno = EIO;
        return false;
    }
    entry->used = info.st_mtim;

    int parts[2];
    if (!stripe_open_parts(directories, entry->id, entry->size, parts)) return false;
    close(parts[0]);
    close(parts[1]);
    return true;
}

static DIR *stripe_open_directory(int directory)
{
    int fd = openat(directory, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) return NULL;
    DIR *stream = fdopendir(fd);
    if (stream == NULL)
    {
        int error = errno;
        close(fd);
        errno = error;
    }
    return stream;
}

static int stripe_read_pair(int directory, const char *name, size_t root, unsigned char identity[16])
{
    int fd = openat(directory, name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return errno == ENOENT ? 0 : -1;

    unsigned char record[25];
    struct stat info;
    bool valid = fstat(fd, &info) == 0 && stripe_private_file(&info) && info.st_size == sizeof(record) &&
        stripe_read_all(fd, record, sizeof(record)) && memcmp(record, pair_magic, sizeof(pair_magic)) == 0 && record[8] == root;
    close(fd);
    if (!valid)
    {
        errno = EINVAL;
        return -1;
    }
    memcpy(identity, record + 9, 16);
    return 1;
}

static int stripe_legacy_files(int root)
{
    int directory = openat(root, ".rtx-checkpoints-v1", O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (directory < 0) return errno == ENOENT || errno == ENOTDIR ? 0 : -1;
    DIR *stream = fdopendir(directory);
    if (stream == NULL)
    {
        int error = errno;
        close(directory);
        errno = error;
        return -1;
    }
    int found = 0;
    int error = 0;
    for (;;)
    {
        errno = 0;
        struct dirent *item = readdir(stream);
        if (item == NULL)
        {
            error = errno;
            break;
        }
        char id[STRIPE_ID_BYTES];
        if (stripe_filename(item->d_name, id) != '\0')
        {
            found = 1;
            break;
        }
    }
    closedir(stream);
    errno = error;
    return error == 0 ? found : -1;
}

static bool stripe_prepare_pair(int directory, size_t root, const unsigned char identity[16])
{
    unsigned char record[25];
    memcpy(record, pair_magic, sizeof(pair_magic));
    record[8] = (unsigned char)root;
    memcpy(record + 9, identity, 16);
    int staged = openat(directory, ".pair-init", O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (staged >= 0)
    {
        unsigned char bytes[sizeof(record)];
        struct stat info;
        bool valid = fstat(staged, &info) == 0 && stripe_private_file(&info) && (uint64_t)info.st_size <= sizeof(bytes) &&
            stripe_read_all(staged, bytes, (size_t)info.st_size) && memcmp(bytes, record, info.st_size < 9 ? (size_t)info.st_size : 9) == 0;
        close(staged);
        if (!valid)
        {
            errno = EINVAL;
            return false;
        }
        if (unlinkat(directory, ".pair-init", 0) != 0) return false;
    }
    else if (errno != ENOENT) return false;

    int fd = openat(directory, ".pair-init", O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    bool synced = stripe_write_all(fd, record, sizeof(record)) && fsync(fd) == 0 && fsync(directory) == 0;
    int error = errno;
    close(fd);
    errno = error;
    return synced;
}

enum StripeScan
{
    STRIPE_SCAN_EMPTY,
    STRIPE_SCAN_RECOVER,
    STRIPE_SCAN_CLEAN
};

static bool stripe_scan(StripeStore *store, enum StripeScan action);

static bool stripe_bind_pair(StripeStore *store)
{
    unsigned char identity[2][16];
    int pair[2];
    for (size_t i = 0; i < 2; ++i)
    {
        pair[i] = stripe_read_pair(store->directory[i], ".pair", i, identity[i]);
        if (pair[i] < 0) return false;
    }
    if (pair[0] != 0 && pair[1] != 0)
    {
        if (memcmp(identity[0], identity[1], sizeof(identity[0])) == 0) return true;
        errno = EINVAL;
        return false;
    }

    /* An interrupted first initialization can have one committed marker. Only
     * its matching staged marker in another root can complete that pair. */
    if (!stripe_scan(store, STRIPE_SCAN_EMPTY)) return false;
    if (pair[0] == 0 && pair[1] == 0)
    {
        ssize_t count;
        do count = getrandom(identity[0], sizeof(identity[0]), 0); while (count < 0 && errno == EINTR);
        if (count < 0) return false;
        if (count != sizeof(identity[0]))
        {
            errno = EIO;
            return false;
        }
        if (!stripe_prepare_pair(store->directory[0], 0, identity[0]) || !stripe_prepare_pair(store->directory[1], 1, identity[0]))
            return false;
    }
    else
    {
        size_t missing = pair[0] == 0 ? 0 : 1;
        if (stripe_read_pair(store->directory[missing], ".pair-init", missing, identity[missing]) != 1 ||
            memcmp(identity[0], identity[1], sizeof(identity[0])) != 0)
        {
            errno = EINVAL;
            return false;
        }
    }

    for (size_t i = 0; i < 2; ++i)
        if (pair[i] == 0 && (renameat2(store->directory[i], ".pair-init", store->directory[i], ".pair", RENAME_NOREPLACE) != 0 ||
            fsync(store->directory[i]) != 0))
            return false;
    return true;
}

static bool stripe_scan_shard(StripeStore *store, const char *prefix, const int directories[2], size_t root, enum StripeScan action)
{
    DIR *directory = stripe_open_directory(directories[root]);
    if (directory == NULL) return false;
    int fd = dirfd(directory);

    int error = 0;
    bool changed = false;
    for (;;)
    {
        errno = 0;
        struct dirent *item = readdir(directory);
        if (item == NULL)
        {
            error = errno;
            break;
        }
        char id[STRIPE_ID_BYTES];
        char kind = stripe_filename(item->d_name, id);
        if (kind == '\0' || memcmp(prefix, id, 2) != 0) continue;
        if (action == STRIPE_SCAN_EMPTY || (root == 0 && kind == '1') || (root == 1 && kind != '1'))
        {
            error = EINVAL;
            break;
        }
        if (action == STRIPE_SCAN_RECOVER && root == 1 && directories[0] < 0)
        {
            printf("Cannot recover checkpoint %s: prefix directory %s is missing from the first root\n", id, prefix);
            error = ENOENT;
            break;
        }
        if (action == STRIPE_SCAN_CLEAN && (kind == 'm' || (kind != 'c' && stripe_lookup(store, id) == NULL)))
        {
            struct stat info;
            if (fstatat(fd, item->d_name, &info, AT_SYMLINK_NOFOLLOW) != 0)
            {
                error = errno;
                break;
            }
            if (!stripe_private_file(&info))
            {
                error = EINVAL;
                break;
            }
            if (unlinkat(fd, item->d_name, 0) != 0)
            {
                error = errno;
                break;
            }
            changed = true;
        }
        if (action == STRIPE_SCAN_RECOVER && kind == 'c')
        {
            StripeEntry *entry = calloc(1, sizeof(*entry));
            if (entry != NULL)
            {
                strcpy(entry->id, id);
                if (stripe_read_manifest(directories, entry))
                {
                    atomic_init(&entry->cancelled, false);
                    entry->committed = entry->visible = true;
                    stripe_insert(store, entry);
                    continue;
                }
            }
            error = errno;
            printf("Cannot recover checkpoint %s: %s\n", id, strerror(error));
            free(entry);
            break;
        }
    }
    if (changed && fsync(fd) != 0 && error == 0) error = errno;
    closedir(directory);
    errno = error;
    return error == 0;
}

static bool stripe_scan(StripeStore *store, enum StripeScan action)
{
    for (size_t prefix = 0; prefix < 256; ++prefix)
    {
        char name[3] = {hex_digits[prefix / 16], hex_digits[prefix % 16], '\0'};
        int directories[2];
        if (!stripe_open_shards(store, name, directories, true)) return false;
        bool scanned = true;
        for (size_t root = 0; scanned && root < 2; ++root)
            if (directories[root] >= 0) scanned = stripe_scan_shard(store, name, directories, root, action);
        stripe_close_shards(directories);
        if (!scanned) return false;
    }
    return true;
}

static int stripe_compare_age(const void *a, const void *b)
{
    const StripeEntry *first = *(StripeEntry *const *)a, *second = *(StripeEntry *const *)b;
    if (first->used.tv_sec != second->used.tv_sec) return first->used.tv_sec < second->used.tv_sec ? -1 : 1;
    if (first->used.tv_nsec != second->used.tv_nsec) return first->used.tv_nsec < second->used.tv_nsec ? -1 : 1;
    return strcmp(first->id, second->id);
}

static bool stripe_restore_order(StripeStore *store)
{
    if (store->entry_count == 0) return true;
    StripeEntry **items = malloc(store->entry_count * sizeof(*items));
    if (items == NULL) return false;
    size_t count = 0;
    for (size_t i = 0; i < store->bucket_count; ++i)
        for (StripeEntry *entry = store->buckets[i]; entry != NULL; entry = entry->bucket_next)
            items[count++] = entry;

    qsort(items, count, sizeof(*items), stripe_compare_age);
    for (size_t i = 0; i < count; ++i)
        stripe_link_newest(store, items[i]);
    free(items);
    return true;
}

static void *stripe_writer(void *argument);
static struct timespec stripe_deadline(int seconds);
static void stripe_flush_access(StripeStore *store, StripeEntry *entry);

static void stripe_report_pending(StripeEntry *entry)
{
    if (entry->visible && !entry->committed && !entry->reported)
    {
        printf("Awaiting disk flush of acknowledged checkpoint %s\n", entry->id);
        entry->reported = true;
    }
}

void stripe_store_report_pending(StripeStore *store)
{
    pthread_mutex_lock(&store->mutex);
    if (store->writer_active != NULL) stripe_report_pending(store->writer_active);
    for (StripeEntry *entry = store->pending_first; entry != NULL; entry = entry->pending) stripe_report_pending(entry);
    pthread_mutex_unlock(&store->mutex);
}

bool stripe_store_close(StripeStore *store, int drain_seconds)
{
    if (store->writer_started)
    {
        stripe_store_report_pending(store);
        pthread_mutex_lock(&store->mutex);
        store->drain_deadline = stripe_deadline(drain_seconds);
        store->stopping = true;
        pthread_cond_broadcast(&store->changed);
        pthread_mutex_unlock(&store->mutex);
        pthread_join(store->writer, NULL);
    }
    for (size_t i = 0; i < store->bucket_count && store->buckets != NULL; ++i)
        for (StripeEntry *entry = store->buckets[i]; entry != NULL;)
        {
            StripeEntry *next = entry->bucket_next;
            if (entry->age_dirty && entry->visible) stripe_flush_access(store, entry);
            stripe_dispose(store, entry);
            entry = next;
        }
    free(store->buckets);
    for (size_t i = 0; i < 2; ++i)
        if (store->directory[i] >= 0) close(store->directory[i]);
    pthread_cond_destroy(&store->changed);
    pthread_mutex_destroy(&store->disk_mutex);
    pthread_mutex_destroy(&store->mutex);
    bool success = !store->drain_failed;
    free(store);
    return success;
}

StripeStore *stripe_store_open(const char *first, const char *second, uint64_t cache_limit)
{
    StripeStore *store = calloc(1, sizeof(*store));
    if (store == NULL) return NULL;
    int error = pthread_mutex_init(&store->mutex, NULL);
    if (error != 0) goto failed_store;
    error = pthread_mutex_init(&store->disk_mutex, NULL);
    if (error != 0) goto failed_mutex;
    pthread_condattr_t attributes;
    error = pthread_condattr_init(&attributes);
    if (error != 0) goto failed_disk_mutex;
    error = pthread_condattr_setclock(&attributes, CLOCK_MONOTONIC);
    if (error == 0) error = pthread_cond_init(&store->changed, &attributes);
    pthread_condattr_destroy(&attributes);
    if (error != 0) goto failed_disk_mutex;
    atomic_init(&store->failed, false);
    store->cache_limit = cache_limit;
    store->directory[0] = store->directory[1] = -1;
    long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0)
    {
        errno = EINVAL;
        goto failed;
    }
    store->page_size = (uint64_t)page_size;
    store->bucket_count = 256;
    store->buckets = calloc(store->bucket_count, sizeof(*store->buckets));
    struct stat info[2];
    const char *paths[2] = {first, second};
    if (store->buckets == NULL) goto failed;
    for (size_t i = 0; i < 2; ++i)
    {
        store->directory[i] = open(paths[i], O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
        if (store->directory[i] < 0 || fstat(store->directory[i], &info[i]) != 0) goto failed;
        if (info[i].st_uid != geteuid() || (info[i].st_mode & 0022) != 0)
        {
            errno = EINVAL;
            goto failed;
        }
        store->device[i] = info[i].st_dev;
        struct statvfs capacity;
        if (fstatvfs(store->directory[i], &capacity) != 0) goto failed;
        if (capacity.f_frsize == 0)
        {
            errno = EIO;
            goto failed;
        }
        store->block_size[i] = capacity.f_frsize;
    }
    if (info[0].st_dev == info[1].st_dev && info[0].st_ino == info[1].st_ino)
    {
        errno = EINVAL;
        goto failed;
    }
    for (size_t i = 0; i < 2; ++i)
    {
        if (flock(store->directory[i], LOCK_EX | LOCK_NB) != 0) goto failed;
        int legacy = stripe_legacy_files(store->directory[i]);
        if (legacy < 0) goto failed;
        if (legacy > 0)
        {
            printf("Checkpoint directory %s contains data in .rtx-checkpoints-v1. Relocate the existing store offline before starting the database.\n", paths[i]);
            errno = EINVAL;
            goto failed;
        }
    }
    store->shared_device = info[0].st_dev == info[1].st_dev;
    if (!stripe_bind_pair(store) || !stripe_scan(store, STRIPE_SCAN_RECOVER) || !stripe_restore_order(store) ||
        !stripe_scan(store, STRIPE_SCAN_CLEAN) || fsync(store->directory[0]) != 0 || fsync(store->directory[1]) != 0)
        goto failed;

    error = pthread_create(&store->writer, NULL, stripe_writer, store);
    if (error != 0)
    {
        errno = error;
        goto failed;
    }
    store->writer_started = true;
    if (store->entry_count != 0) printf("Recovered %zu checkpoints\n", store->entry_count);
    return store;

failed:
    error = errno;
    stripe_store_close(store, 0);
    errno = error;
    return NULL;

failed_disk_mutex:
    pthread_mutex_destroy(&store->disk_mutex);
failed_mutex:
    pthread_mutex_destroy(&store->mutex);
failed_store:
    free(store);
    errno = error;
    return NULL;
}

bool stripe_store_spans_devices(const StripeStore *store)
{
    return !store->shared_device;
}

static bool stripe_remove_file(int directory, const char *id, char kind)
{
    char name[STRIPE_NAME_BYTES];
    stripe_name(name, id, kind);
    return unlinkat(directory, name, 0) == 0 || errno == ENOENT;
}

static bool stripe_remove_committed(StripeStore *store, StripeEntry *entry)
{
    entry->visible = false;
    pthread_mutex_unlock(&store->mutex);
    int directories[2];
    bool removed = stripe_open_shards(store, entry->id, directories, false) &&
        stripe_remove_file(directories[0], entry->id, 'c') && fsync(directories[0]) == 0 &&
        stripe_remove_file(directories[0], entry->id, '0') && stripe_remove_file(directories[1], entry->id, '1') &&
        fsync(directories[0]) == 0 && fsync(directories[1]) == 0;
    stripe_close_shards(directories);
    int error = errno;
    pthread_mutex_lock(&store->mutex);
    if (!removed)
    {
        store->failed = true;
        errno = error;
        return false;
    }
    stripe_remove(store, entry);
    return true;
}

static uint64_t stripe_blocks(uint64_t bytes, uint64_t block_size)
{
    return bytes / block_size + (bytes % block_size != 0);
}

static void stripe_claim(StripeStore *store, uint64_t size, const uint64_t block_size[2], StripeSpace claim[2])
{
    uint64_t parts[2];
    stripe_sizes(size, parts);
    claim[0] = (StripeSpace){stripe_blocks(parts[0], block_size[0]) + stripe_blocks(16, block_size[0]), 2};
    claim[1] = (StripeSpace){stripe_blocks(parts[1], block_size[1]), 1};
    if (store->shared_device)
    {
        claim[0].blocks += claim[1].blocks;
        claim[0].inodes += claim[1].inodes;
        claim[1] = (StripeSpace){0};
    }
}

/* Virtual claims cover requests before fallocate has charged the filesystem.
 * Keep the claim during allocation, so simultaneous admission is conservative. */
static void stripe_pending_claim(StripeStore *store, StripeEntry *entry, bool add)
{
    assert(entry->disk_claimed != add);
    StripeSpace claim[2];
    stripe_claim(store, entry->size, store->block_size, claim);
    for (size_t i = 0; i < 2; ++i)
    {
        StripeSpace *device = &claim[store->shared_device ? 0 : i];
        ++device->blocks;
        ++device->inodes;
    }
    for (size_t i = 0; i < 2; ++i)
        if (add)
        {
            store->pending_space[i].blocks += claim[i].blocks;
            store->pending_space[i].inodes += claim[i].inodes;
        }
        else
        {
            store->pending_space[i].blocks -= claim[i].blocks;
            store->pending_space[i].inodes -= claim[i].inodes;
        }
    entry->disk_claimed = add;
    if (!add) ++store->space_generation;
}

static uint64_t stripe_shortfall(uint64_t required, uint64_t available)
{
    return required > available ? required - available : 0;
}

static bool stripe_space_missing(const StripeSpace shortage[2])
{
    return shortage[0].blocks != 0 || shortage[0].inodes != 0 || shortage[1].blocks != 0 || shortage[1].inodes != 0;
}

static bool stripe_reclaim(StripeStore *store, const StripeEntry *entry, const uint64_t block_size[2], StripeSpace shortage[2])
{
    if (entry->readers != 0 || !entry->visible) return false;
    StripeSpace claim[2];
    stripe_claim(store, entry->size, block_size, claim);
    bool helps = false;
    for (size_t i = 0; i < 2; ++i)
    {
        if ((shortage[i].blocks != 0 && claim[i].blocks != 0) || (shortage[i].inodes != 0 && claim[i].inodes != 0))
            helps = true;
        shortage[i].blocks = stripe_shortfall(shortage[i].blocks, claim[i].blocks);
        shortage[i].inodes = stripe_shortfall(shortage[i].inodes, claim[i].inodes);
    }
    return helps;
}

static bool stripe_get_capacity(const StripeStore *store, struct statvfs capacity[2])
{
    size_t devices = store->shared_device ? 1 : 2;
    for (size_t i = 0; i < devices; ++i)
        if (fstatvfs(store->directory[i], &capacity[i]) != 0) return false;
    return true;
}

static enum StripeResult stripe_space_check(StripeStore *store, uint64_t size, const int directories[2], bool include_pending,
    const struct statvfs capacity[2], StripeSpace shortage[2])
{
    size_t devices = store->shared_device ? 1 : 2;
    StripeSpace need[2];
    stripe_claim(store, size, store->block_size, need);
    for (size_t i = 0; i < 2; ++i)
        if (directories == NULL || directories[i] < 0)
        {
            StripeSpace *device = &need[store->shared_device ? 0 : i];
            ++device->blocks;
            ++device->inodes;
        }
    for (size_t i = 0; i < devices; ++i)
    {
        /* f_bavail clamps at zero, so statvfs cannot tell us how many blocks
         * must be freed before filesystem-reserved space stops absorbing them. */
        if (capacity[i].f_bavail == 0) return STRIPE_NO_SPACE;
        uint64_t headroom = capacity[i].f_blocks / 100;
        uint64_t maximum = stripe_blocks(128u * 1024u * 1024u, store->block_size[i]);
        if (headroom > maximum) headroom = maximum;
        if (include_pending)
        {
            need[i].blocks += store->pending_space[i].blocks;
            need[i].inodes += store->pending_space[i].inodes;
        }
        if (need[i].blocks > stripe_shortfall(capacity[i].f_blocks, headroom) ||
            (capacity[i].f_files != 0 && need[i].inodes > capacity[i].f_files))
            return STRIPE_NO_SPACE;
        shortage[i].blocks = stripe_shortfall(need[i].blocks + headroom, capacity[i].f_bavail);
        if (capacity[i].f_files != 0) shortage[i].inodes = stripe_shortfall(need[i].inodes, capacity[i].f_favail);
    }
    return STRIPE_OK;
}

static bool stripe_can_reclaim(StripeStore *store, StripeSpace shortage[2])
{
    for (StripeEntry *entry = store->oldest; entry != NULL && stripe_space_missing(shortage); entry = entry->newer)
        stripe_reclaim(store, entry, store->block_size, shortage);
    return !stripe_space_missing(shortage);
}

static enum StripeResult stripe_check_capacity(StripeStore *store, uint64_t size, const struct statvfs capacity[2])
{
    StripeSpace shortage[2] = {0};
    enum StripeResult result = stripe_space_check(store, size, NULL, true, capacity, shortage);
    return result == STRIPE_OK && !stripe_can_reclaim(store, shortage) ? STRIPE_NO_SPACE : result;
}

static enum StripeResult stripe_make_space(StripeStore *store, uint64_t size, const int directories[2])
{
    for (;;)
    {
        struct statvfs capacity[2];
        if (!stripe_get_capacity(store, capacity)) return STRIPE_ERROR;
        StripeSpace shortage[2] = {0};
        enum StripeResult result = stripe_space_check(store, size, directories, false, capacity, shortage);
        if (result != STRIPE_OK || !stripe_space_missing(shortage)) return result;

        pthread_mutex_lock(&store->mutex);
        StripeSpace remaining[2] = {shortage[0], shortage[1]};
        if (!stripe_can_reclaim(store, remaining))
        {
            pthread_mutex_unlock(&store->mutex);
            return STRIPE_NO_SPACE;
        }

        /* Hide the whole proven set before deleting any of it. Readers may
         * reorder or pin other checkpoints while each deletion is synced. */
        StripeEntry *victims = NULL, **next_victim = &victims;
        for (StripeEntry *entry = store->oldest; entry != NULL && stripe_space_missing(shortage); entry = entry->newer)
            if (stripe_reclaim(store, entry, store->block_size, shortage))
            {
                entry->visible = false;
                *next_victim = entry;
                next_victim = &entry->reclaim_next;
            }
        *next_victim = NULL;
        while (victims != NULL)
        {
            StripeEntry *entry = victims;
            victims = entry->reclaim_next;
            char id[STRIPE_ID_BYTES];
            memcpy(id, entry->id, sizeof(id));
            if (!stripe_remove_committed(store, entry))
            {
                for (; victims != NULL; victims = victims->reclaim_next) victims->visible = true;
                pthread_mutex_unlock(&store->mutex);
                return STRIPE_ERROR;
            }
            printf("Evicted checkpoint %s\n", id);
        }
        pthread_mutex_unlock(&store->mutex);
    }
}

static int stripe_create_shard(StripeStore *store, size_t root, const char *id)
{
    char name[3] = {id[0], id[1], '\0'};
    if (mkdirat(store->directory[root], name, 0700) != 0) return -1;
    if (fsync(store->directory[root]) != 0)
    {
        store->failed = true;
        return -1;
    }
    return stripe_open_shard(store, root, name);
}

static int stripe_create(int directory, const char *id, char kind)
{
    char name[STRIPE_NAME_BYTES];
    stripe_name(name, id, kind);
    return openat(directory, name, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
}

static void stripe_release_files(StripeStore *store, const StripeEntry *entry, StripeFiles *files, bool clean)
{
    int error = errno;
    if (files->manifest >= 0)
    {
        close(files->manifest);
        if (clean && !stripe_remove_file(files->directory[0], entry->id, 'm')) store->failed = true;
    }
    for (size_t i = 0; i < 2; ++i)
        if (files->part[i] >= 0)
        {
            close(files->part[i]);
            if (clean && !stripe_remove_file(files->directory[i], entry->id, (char)('0' + i))) store->failed = true;
        }
    stripe_close_shards(files->directory);
    errno = error;
}

static bool stripe_space_error(int error)
{
    return error == ENOSPC || error == EDQUOT;
}

static int stripe_time_compare(struct timespec a, struct timespec b)
{
    if (a.tv_sec != b.tv_sec) return a.tv_sec < b.tv_sec ? -1 : 1;
    return (a.tv_nsec > b.tv_nsec) - (a.tv_nsec < b.tv_nsec);
}

static struct timespec stripe_deadline(int seconds)
{
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    time.tv_sec += seconds;
    return time;
}

/* The caller owns the index lock on entry and return. A cold duplicate keeps
 * a pin during filesystem validation, then rechecks its generation. */
static enum StripeResult stripe_upload_status(StripeStore *store, const char *id)
{
    for (StripeEntry *entry = stripe_lookup(store, id); entry != NULL; entry = stripe_lookup(store, id))
    {
        if (!entry->visible) return STRIPE_BUSY;
        if (entry->data != NULL && !entry->warming) return STRIPE_EXISTS;
        if (store->failed) break;

        ++entry->readers;
        pthread_mutex_unlock(&store->mutex);
        int parts[2];
        bool valid = stripe_open_entry_parts(store, entry, parts);
        int error = errno;
        if (valid) stripe_close_shards(parts);
        pthread_mutex_lock(&store->mutex);
        bool visible = entry->visible;
        stripe_unpin(store, entry);
        if (!visible) continue;
        if (store->failed) break;
        errno = error;
        return valid ? STRIPE_EXISTS : STRIPE_ERROR;
    }
    if (store->failed)
    {
        errno = EIO;
        return STRIPE_ERROR;
    }
    return STRIPE_OK;
}

static enum StripeResult stripe_admit_upload(StripeStore *store, StripeEntry *entry)
{
    for (int attempt = 0; attempt < 4; ++attempt)
    {
        enum StripeResult result = stripe_upload_status(store, entry->id);
        if (result != STRIPE_OK) return result;
        uint64_t generation = store->space_generation;
        pthread_mutex_unlock(&store->mutex);
        struct statvfs capacity[2];
        bool read = stripe_get_capacity(store, capacity);
        pthread_mutex_lock(&store->mutex);
        if (!read) return STRIPE_ERROR;
        result = stripe_upload_status(store, entry->id);
        if (result != STRIPE_OK) return result;
        /* A released virtual claim may now be charged on disk. Refresh a
         * snapshot taken before that transfer to avoid optimistic admission. */
        if (generation != store->space_generation) continue;
        result = stripe_check_capacity(store, entry->size, capacity);
        if (result == STRIPE_OK && !stripe_cache_reserve(store, entry, false)) result = STRIPE_AGAIN;
        return result;
    }
    return STRIPE_AGAIN;
}

enum StripeResult stripe_begin_upload(StripeStore *store, const char *id, uint64_t size, StripeUpload *upload)
{
    assert(stripe_valid_id(id) && size <= SIZE_MAX && size <= INT64_MAX);
    pthread_mutex_lock(&store->mutex);
    enum StripeResult result = stripe_upload_status(store, id);
    pthread_mutex_unlock(&store->mutex);
    if (result != STRIPE_OK) return result;

    StripeEntry *entry = calloc(1, sizeof(*entry));
    if (entry == NULL) return STRIPE_ERROR;
    strcpy(entry->id, id);
    entry->size = size;
    atomic_init(&entry->cancelled, false);

    pthread_mutex_lock(&store->mutex);
    result = stripe_admit_upload(store, entry);
    if (result == STRIPE_AGAIN && store->waiting_uploads < 4 && stripe_cache_charge(store, size) <= store->cache_limit)
    {
        ++store->waiting_uploads;
        struct timespec deadline = stripe_deadline(2);
        while (result == STRIPE_AGAIN && pthread_cond_timedwait(&store->changed, &store->mutex, &deadline) == 0)
            result = stripe_admit_upload(store, entry);
        --store->waiting_uploads;
    }
    if (result == STRIPE_OK)
    {
        stripe_pending_claim(store, entry, true);
        stripe_insert(store, entry);
        *upload = (StripeUpload){.entry = entry, .data = entry->data};
    }
    else free(entry);
    pthread_mutex_unlock(&store->mutex);
    return result;
}

bool stripe_upload_cancelled(const StripeUpload *upload)
{
    return atomic_load_explicit(&upload->entry->cancelled, memory_order_relaxed);
}

static void stripe_enqueue(StripeStore *store, StripeEntry *entry)
{
    entry->pending = NULL;
    if (store->pending_last == NULL) store->pending_first = entry;
    else store->pending_last->pending = entry;
    store->pending_last = entry;
    pthread_cond_broadcast(&store->changed);
}

enum StripeResult stripe_finish_upload(StripeStore *store, StripeUpload *upload, bool complete)
{
    StripeEntry *entry = upload->entry;
    pthread_mutex_lock(&store->mutex);
    bool cancelled = stripe_upload_cancelled(upload);
    bool failed = store->failed;
    if (complete && !cancelled && !failed)
    {
        entry->visible = true;
        stripe_cache_hit(entry);
        stripe_cache_touch(store, entry);
        stripe_enqueue(store, entry);
    }
    else
    {
        stripe_remove(store, entry);
        pthread_cond_broadcast(&store->changed);
    }
    pthread_mutex_unlock(&store->mutex);
    if (cancelled) return STRIPE_CANCELLED;
    if (failed)
    {
        errno = EIO;
        return STRIPE_ERROR;
    }
    return STRIPE_OK;
}

static enum StripeResult stripe_prepare_files(StripeStore *store, StripeEntry *entry, StripeFiles *files)
{
    if (store->failed)
    {
        errno = EIO;
        return STRIPE_ERROR;
    }
    if (!stripe_open_shards(store, entry->id, files->directory, true)) return STRIPE_ERROR;
    enum StripeResult space = stripe_make_space(store, entry->size, files->directory);
    if (space != STRIPE_OK) return space;
    uint64_t parts[2];
    stripe_sizes(entry->size, parts);
    for (size_t i = 0; i < 2; ++i)
    {
        if (files->directory[i] < 0)
        {
            files->directory[i] = stripe_create_shard(store, i, entry->id);
            if (files->directory[i] < 0) goto failed;
        }
        files->part[i] = stripe_create(files->directory[i], entry->id, (char)('0' + i));
        if (files->part[i] < 0 || (parts[i] != 0 && fallocate(files->part[i], 0, 0, (off_t)parts[i]) != 0)) goto failed;
    }
    files->manifest = stripe_create(files->directory[0], entry->id, 'm');
    if (files->manifest < 0 || fallocate(files->manifest, 0, 0, 16) != 0) goto failed;
    return STRIPE_OK;

failed:
    return stripe_space_error(errno) || errno == EFBIG ? STRIPE_NO_SPACE : STRIPE_ERROR;
}

static bool stripe_write_parts(StripeStore *store, StripeEntry *entry, StripeFiles *files)
{
    bool writeback = store->shared_device == false && entry->size > RTX_STRIPE_BYTES;
    for (uint64_t offset = 0, stripe = 0; offset < entry->size; ++stripe)
    {
        if (atomic_load_explicit(&entry->cancelled, memory_order_relaxed)) return false;
        size_t bytes = entry->size - offset < RTX_STRIPE_BYTES ? (size_t)(entry->size - offset) : RTX_STRIPE_BYTES;
        int part = files->part[stripe % 2];
        if (!stripe_write_all(part, entry->data + offset, bytes)) return false;
        if (writeback && sync_file_range(part, (off_t)(stripe / 2 * RTX_STRIPE_BYTES), (off_t)bytes, SYNC_FILE_RANGE_WRITE) != 0)
        {
            if (errno != EINVAL && errno != ENOSYS && errno != EOPNOTSUPP) return false;
            writeback = false;
        }
        offset += bytes;
    }
    return !atomic_load_explicit(&entry->cancelled, memory_order_relaxed) &&
        fdatasync(files->part[0]) == 0 && fdatasync(files->part[1]) == 0;
}

static bool stripe_publish_manifest(StripeStore *store, StripeEntry *entry, StripeFiles *files, bool *published)
{
    char temporary[STRIPE_NAME_BYTES], manifest[STRIPE_NAME_BYTES];
    stripe_name(temporary, entry->id, 'm');
    stripe_name(manifest, entry->id, 'c');
    unsigned char bytes[16];
    memcpy(bytes, manifest_magic, sizeof(manifest_magic));
    for (size_t i = 0; i < 8; ++i)
        bytes[8 + i] = (unsigned char)(entry->size >> (8 * i));

    *published = stripe_write_all(files->manifest, bytes, sizeof(bytes)) && fdatasync(files->manifest) == 0 &&
        fsync(files->directory[1]) == 0 && fsync(files->directory[0]) == 0 &&
        renameat2(files->directory[0], temporary, files->directory[0], manifest, RENAME_NOREPLACE) == 0;
    if (!*published) return false;
    for (int attempt = 0; fsync(files->directory[0]) != 0; ++attempt)
    {
        if (attempt == 2)
        {
            store->failed = true; /* Recovery decides whether the rename survived. */
            return false;
        }
    }
    pthread_mutex_lock(&store->mutex);
    entry->committed = true;
    stripe_link_newest(store, entry);
    pthread_mutex_unlock(&store->mutex);
    return true;
}

static int stripe_persist(StripeStore *store, StripeEntry *entry)
{
    StripeFiles files = {.directory = {-1, -1}, .part = {-1, -1}, .manifest = -1};
    pthread_mutex_lock(&store->disk_mutex);
    enum StripeResult result = atomic_load_explicit(&entry->cancelled, memory_order_relaxed) ?
        STRIPE_CANCELLED : stripe_prepare_files(store, entry, &files);
    int error = result == STRIPE_NO_SPACE ? ENOSPC : result == STRIPE_ERROR ? errno : 0;
    if (result == STRIPE_OK)
    {
        pthread_mutex_lock(&store->mutex);
        stripe_pending_claim(store, entry, false);
        pthread_mutex_unlock(&store->mutex);
    }
    pthread_mutex_unlock(&store->disk_mutex);

    bool written = result == STRIPE_OK && stripe_write_parts(store, entry, &files);
    if (result == STRIPE_OK && !written) error = errno;
    pthread_mutex_lock(&store->disk_mutex);
    bool published = false;
    if (atomic_load_explicit(&entry->cancelled, memory_order_relaxed)) error = 0;
    else if (written && store->failed) error = EIO;
    else if (written && !stripe_publish_manifest(store, entry, &files, &published)) error = errno;
    if (result == STRIPE_OK && error != 0 && !published)
    {
        pthread_mutex_lock(&store->mutex);
        stripe_pending_claim(store, entry, true);
        pthread_mutex_unlock(&store->mutex);
    }
    stripe_release_files(store, entry, &files, !published);
    pthread_mutex_unlock(&store->disk_mutex);
    return error;
}

static void *stripe_writer(void *argument)
{
    StripeStore *store = argument;
    pthread_mutex_lock(&store->mutex);
    while (store->pending_first != NULL || !store->stopping)
    {
        struct timespec now = stripe_deadline(0), next = {0};
        StripeEntry *entry = store->pending_first, *previous = NULL;
        if (store->stopping && stripe_time_compare(now, store->drain_deadline) >= 0)
        {
            for (; entry != NULL; entry = entry->pending)
                if (!atomic_load_explicit(&entry->cancelled, memory_order_relaxed))
                {
                    int error = entry->persist_error != 0 ? entry->persist_error : ETIMEDOUT;
                    printf("Cannot flush acknowledged checkpoint %s: %s\n", entry->id, strerror(error));
                    store->drain_failed = true;
                }
            break;
        }
        while (entry != NULL && !atomic_load_explicit(&entry->cancelled, memory_order_relaxed) &&
            stripe_time_compare(entry->retry_at, now) > 0)
        {
            if (next.tv_sec == 0 || stripe_time_compare(entry->retry_at, next) < 0) next = entry->retry_at;
            previous = entry;
            entry = entry->pending;
        }
        if (entry == NULL)
        {
            if (store->stopping && (next.tv_sec == 0 || stripe_time_compare(store->drain_deadline, next) < 0))
                next = store->drain_deadline;
            if (next.tv_sec == 0) pthread_cond_wait(&store->changed, &store->mutex);
            else pthread_cond_timedwait(&store->changed, &store->mutex, &next);
            continue;
        }
        if (previous == NULL) store->pending_first = entry->pending;
        else previous->pending = entry->pending;
        if (entry == store->pending_last) store->pending_last = previous;
        store->writer_active = entry;
        ++entry->readers;
        pthread_mutex_unlock(&store->mutex);

        int error = stripe_persist(store, entry);

        pthread_mutex_lock(&store->mutex);
        store->writer_active = NULL;
        if (atomic_load_explicit(&entry->cancelled, memory_order_relaxed))
            stripe_remove(store, entry);
        else if (error != 0)
        {
            if (error != entry->persist_error)
                printf("Cannot persist checkpoint %s yet: %s. Retaining it in RAM and retrying.\n", entry->id, strerror(error));
            entry->persist_error = error;
            entry->retry_at = stripe_deadline(1);
            stripe_enqueue(store, entry);
        }
        stripe_unpin(store, entry);
        pthread_cond_broadcast(&store->changed);
    }
    pthread_mutex_unlock(&store->mutex);
    return NULL;
}

static void stripe_flush_access(StripeStore *store, StripeEntry *entry)
{
    char shard[3] = {entry->id[0], entry->id[1], '\0'};
    int directory = stripe_open_shard(store, 0, shard);
    if (directory >= 0)
    {
        char manifest[STRIPE_NAME_BYTES];
        stripe_name(manifest, entry->id, 'c');
        struct timespec times[2] = {{.tv_nsec = UTIME_OMIT}, entry->used};
        if (utimensat(directory, manifest, times, AT_SYMLINK_NOFOLLOW) != 0)
            printf("Cannot persist last access to checkpoint %s: %s\n", entry->id, strerror(errno));
        close(directory);
    }
}

enum StripeResult stripe_open_read(StripeStore *store, const char *id, StripeRead *reader, bool warm)
{
    assert(stripe_valid_id(id));
    pthread_mutex_lock(&store->mutex);
    StripeEntry *entry = stripe_lookup(store, id);
    if (entry != NULL && !entry->visible && !atomic_load_explicit(&entry->cancelled, memory_order_relaxed) &&
        !entry->committed && store->waiting_readers < 4)
    {
        ++store->waiting_readers;
        struct timespec deadline = stripe_deadline(2);
        do
        {
            int error = pthread_cond_timedwait(&store->changed, &store->mutex, &deadline);
            entry = stripe_lookup(store, id);
            if (error != 0) break;
        }
        while (entry != NULL && !entry->visible && !atomic_load_explicit(&entry->cancelled, memory_order_relaxed) && !entry->committed);
        --store->waiting_readers;
    }
    enum StripeResult result = STRIPE_ERROR;
    if (entry == NULL || atomic_load_explicit(&entry->cancelled, memory_order_relaxed))
        result = STRIPE_MISSING;
    else if (!entry->visible)
        result = entry->committed ? STRIPE_MISSING : STRIPE_AGAIN;
    else if (entry->data != NULL && !entry->warming)
    {
        *reader = (StripeRead){.entry = entry, .part = {-1, -1}, .size = entry->size, .data = entry->data};
        ++entry->readers;
        if (warm)
        {
            stripe_cache_hit(entry);
            stripe_cache_touch(store, entry);
        }
        result = STRIPE_OK;
    }
    else if (store->failed)
        errno = EIO;
    else
    {
        ++entry->readers;
        pthread_mutex_unlock(&store->mutex);
        int parts[2];
        bool valid = stripe_open_entry_parts(store, entry, parts);
        int error = errno;
        pthread_mutex_lock(&store->mutex);
        if (!valid || !entry->visible || store->failed)
        {
            if (!entry->visible) result = STRIPE_MISSING;
            else if (store->failed) error = EIO;
            stripe_unpin(store, entry);
            pthread_mutex_unlock(&store->mutex);
            if (valid) stripe_close_shards(parts);
            errno = error;
            return result;
        }
        *reader = (StripeRead){.entry = entry, .part = {parts[0], parts[1]}, .size = entry->size};
        if (warm && entry->data == NULL && store->waiting_uploads == 0 && stripe_cache_reserve(store, entry, true))
        {
            entry->warming = reader->warming = true;
            reader->data = entry->data;
        }
        result = STRIPE_OK;
    }

    if (result == STRIPE_OK && entry->committed && entry != store->newest)
    {
        stripe_unlink_lru(store, entry);
        stripe_link_newest(store, entry);
        clock_gettime(CLOCK_REALTIME, &entry->used);
        entry->age_dirty = true;
    }
    pthread_mutex_unlock(&store->mutex);
    return result;
}

void stripe_close_read(StripeStore *store, StripeRead *reader, bool complete)
{
    for (size_t i = 0; i < 2; ++i)
        if (reader->part[i] >= 0) close(reader->part[i]);
    pthread_mutex_lock(&store->mutex);
    StripeEntry *entry = reader->entry;
    if (complete && reader->part[0] >= 0 && !entry->removed) stripe_cache_hit(entry);
    if (reader->warming)
    {
        entry->warming = false;
        if (complete && !entry->removed) stripe_cache_touch(store, entry);
        else stripe_cache_release(store, entry);
    }
    stripe_unpin(store, entry);
    pthread_mutex_unlock(&store->mutex);
}

enum StripeResult stripe_delete(StripeStore *store, const char *id)
{
    assert(stripe_valid_id(id));
    pthread_mutex_lock(&store->disk_mutex);
    pthread_mutex_lock(&store->mutex);
    StripeEntry *entry = stripe_lookup(store, id);
    enum StripeResult result;
    if (store->failed)
    {
        errno = EIO;
        result = STRIPE_ERROR;
    }
    else if (entry == NULL)
        result = STRIPE_MISSING;
    else if (!entry->committed)
    {
        result = atomic_exchange_explicit(&entry->cancelled, true, memory_order_relaxed) ? STRIPE_MISSING : STRIPE_OK;
        entry->visible = false;
        pthread_cond_broadcast(&store->changed);
    }
    else
        result = stripe_remove_committed(store, entry) ? STRIPE_OK : STRIPE_ERROR;
    pthread_mutex_unlock(&store->mutex);
    pthread_mutex_unlock(&store->disk_mutex);
    return result;
}
