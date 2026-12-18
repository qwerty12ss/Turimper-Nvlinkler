// Online replacement for immutable expert weights. Both ranks use the same
// IDs and integer scores. An expert active anywhere in the current window
// cannot be a victim. The table is private to this stream until fetch ends.
struct Policy {
    int *score, *stats;
    int boost;
    Plan *plan;
    U *stage;
};
static Policy policies[72][2];
// Counters for distinct loads, route references, promotions, and all missed references.
extern "C" int policy_counters() { return 4; }
extern "C" const char *set_policy(int i, int rank, int *score, int *stats, int boost, Plan *plan,
                                  U *scratch) {
    try {
        if (i < 0 || i >= int(layers.size()) || rank < 0 || rank > 1)
            throw std::runtime_error("invalid policy");
        policies[i][rank] = {score, stats, boost, plan, scratch};
    }
    GUARD;
}
__global__ void replace(Bank bank, Policy policy, const Route *routes, int cells) {
    int e = threadIdx.x;
    __shared__ int freq[E], index[E], nmiss, choice, which[64], best[16];
    if (e < cells)
        which[e] = routes[e / T].ids[e % T];
    freq[e] = 0;
    index[e] = bank.slot[e];
    if (!e)
        nmiss = 0;
    __syncthreads();
    if (e < cells)
        atomicAdd(freq + which[e], 1);
    __syncthreads();
    int h = freq[e];
    int priority = policy.score[e];
    if (h) {
        priority = min(2000000, priority + policy.boost * h);
        policy.score[e] = priority;
        if (index[e] < 0) {
            atomicAdd(&nmiss, 1);
        }
    }
    __syncthreads();
    // Miss order is independent of CTA scheduling and identical on both ranks.
    if (!e) {
        int n = 0, missed = 0;
        for (int j = 0; j < cells; j++) {
            int t = which[j];
            if (index[t] >= 0)
                continue;
            ++missed;
            int k = 0;
            while (k < n && policy.plan->ids[k] != t)
                k++;
            if (k == n)
                policy.plan->ids[n++] = t;
        }
        policy.plan->jobs = n;
        policy.stats[0] += n;
        policy.stats[1] += cells;
        policy.stats[3] += missed;
    }
    __syncthreads();
    int value = (!h && index[e] >= 0) ? (priority * 512 + 511 - e) : INT_MAX;
    for (int j = 0; j < nmiss; j++) {
        int v = value;
#pragma unroll
        for (int u = 16; u; u /= 2)
            v = min(v, __shfl_xor_sync(~0u, v, u));
        if (!(e & 31))
            best[e >> 5] = v;
        __syncthreads();
        if (e < 32) {
            v = e < 16 ? best[e] : INT_MAX;
#pragma unroll
            for (int u = 16; u; u /= 2)
                v = min(v, __shfl_xor_sync(~0u, v, u));
            if (!e) {
                int new_id = policy.plan->ids[j];
                int pick = policy.score[new_id] * 512 + 511 - new_id;
                int victim = pick > v ? 511 - (v & 511) : -1;
                choice = victim;
                if (victim >= 0) {
                    index[new_id] = index[victim];
                    index[victim] = -1;
                    ++policy.stats[2];
                }
                policy.plan->dest[j] = index[new_id];
            }
        }
        __syncthreads();
        if (e == choice)
            value = INT_MAX;
        __syncthreads();
    }
    if (index[e] != bank.slot[e])
        const_cast<int *>(bank.slot)[e] = index[e];
    if (e < cells) {
        int pos = index[which[e]];
        if (pos < 0) {
            int k = 0;
            while (k < nmiss && policy.plan->ids[k] != which[e])
                ++k;
            pos = -1 - k;
        }
        policy.plan->slot[e] = pos;
    }
}
