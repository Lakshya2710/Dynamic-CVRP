// ═══════════════════════════════════════════════════════════════════════════════
// d-cvrp.cu — GPU-Accelerated Dynamic CVRP Batch Processing
//
// Usage:
//   d-cvrp [-v] [-t] <in.vrp> <in.sol> <out.sol> <out.vrp> <events.txt>
//
// The events.txt file should contain lines like:
//   ADD 150.5 100.2 5.0
//   DEL 42
// ═══════════════════════════════════════════════════════════════════════════════

#include <algorithm>
#include <cassert>
#include <cmath>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/extrema.h>

#define cudaCheckError(call)                                                   \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__       \
                      << " — " << cudaGetErrorString(err) << "\n";            \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

static constexpr double MY_EPSILON  = 0.00001;
static constexpr double PI_VAL      = 3.14159265359;
static constexpr int    NB_GRANULAR = 20;  

struct MoveMetrics {
    std::string name;
    long long attempts = 0;
    long long successes = 0;
    double time_spent_ms = 0.0;
    double cost_yield = 0.0;
};

struct CircleSector {
    int start = 0, end = 0;
    static int positive_mod(int i) { return (i % 65536 + 65536) % 65536; }
    void initialize(int p) { start = end = p; }
    bool isEnclosed(int p) const { return positive_mod(p - start) <= positive_mod(end - start); }
    static bool overlap(const CircleSector& a, const CircleSector& b) {
        return positive_mod(b.start - a.start) <= positive_mod(a.end - a.start)
            || positive_mod(a.start - b.start) <= positive_mod(b.end - b.start);
    }
    void extend(int p) {
        if (!isEnclosed(p)) {
            if (positive_mod(p - end) <= positive_mod(start - p)) end = p;
            else start = p;
        }
    }
};

struct Client { double serviceDuration = 0.0; double demand = 0.0; int polarAngle = 0; };
struct Route;
struct Node {
    bool isDepot = false; int cour = 0; int position = 0; int whenLastTestedRI = -1;  
    Node* next = nullptr; Node* prev = nullptr; Route* route = nullptr;
    double cumulatedLoad = 0.0; double cumulatedTime = 0.0;
    double cumulatedReversalDistance = 0.0; double deltaRemoval = 0.0;     
};
struct Route {
    int cour = 0; int nbCustomers = 0; int whenLastModified = 0; int whenLastTestedSWAPStar = -1;
    Node* depot = nullptr; double duration = 0.0; double load = 0.0;
    double reversalDistance = 0.0; double penalty = 0.0;
    double polarAngleBarycenter = 0.0; CircleSector sector;
    
    // NEW: Dirty flag for Lazy Matrix Evaluation
    bool isDirty = true; 
};

struct ThreeBestInsert {
    int whenLastCalculated = -1; double bestCost[3]{}; Node* bestLocation[3]{};
    void compareAndAdd(double c, Node* p) {
        if (c >= bestCost[2]) return;
        if (c >= bestCost[1])      { bestCost[2]=c; bestLocation[2]=p; }
        else if (c >= bestCost[0]) { bestCost[2]=bestCost[1]; bestLocation[2]=bestLocation[1]; bestCost[1]=c; bestLocation[1]=p; }
        else                       { bestCost[2]=bestCost[1]; bestLocation[2]=bestLocation[1]; bestCost[1]=bestCost[0]; bestLocation[1]=bestLocation[0]; bestCost[0]=c; bestLocation[0]=p; }
    }
    void reset() { bestCost[0] = bestCost[1] = bestCost[2] = 1.e30; bestLocation[0] = bestLocation[1] = bestLocation[2] = nullptr; }
    ThreeBestInsert() { reset(); }
};

struct SwapStarElement {
    double moveCost      = 1.e30;
    Node* U             = nullptr;
    Node* bestPositionU = nullptr;
    Node* V             = nullptr;
    Node* bestPositionV = nullptr;
};

class CVRPEngine {
public:
    bool verbose = false;
    bool timecheck = false;
    virtual ~CVRPEngine() = default;

protected:
    int nbClients = 0; int nbVehicles = 0; double vehicleCap = 0.0; double durationLimit = 1.e30; double maxDist = 0.0, maxDemand = 0.0;
    std::vector<Client> cli; std::vector<float> coordX; std::vector<float> coordY; std::vector<std::vector<int>> correlated;
    inline float d(int i, int j) const { float dx = coordX[i]-coordX[j]; float dy = coordY[i]-coordY[j]; return roundf(sqrtf(dx*dx+dy*dy)); }
    std::string vrpName = "", vrpComment = "", vrpType = "CVRP", edgeWeightType = "EUC_2D";
    std::vector<std::vector<int>> solRoutes; long long solCost = 0;
    double penCapLS = 1.0, penDurLS = 0.0;
    std::vector<Node> nodesCli, lsDepots, lsDepotsEnd; std::vector<Route> lsRoutes;
    std::set<int> emptyRoutes; std::vector<ThreeBestInsert> cacheUintoV, cacheVintoU;
    int nbMoves = 0; bool searchCompleted = false; std::minstd_rand rng{42};
    Node *nodeU=nullptr, *nodeX=nullptr, *nodeV=nullptr, *nodeY=nullptr;
    Route *routeU=nullptr, *routeV=nullptr;
    int nUPrev=0, nU=0, nX=0, nXNext=0, nVPrev=0, nV=0, nY=0, nYNext=0;
    double ldU=0, ldX=0, ldV=0, ldY=0, svU=0, svX=0, svV=0, svY=0; bool intraRoute = false;

    std::vector<MoveMetrics> metrics;

    void parseVRP(const std::string& path);
    void parseSolution(const std::string& path);
    void computeCorrelated();
    void allocateLS(int numRouteSlots);
    void updateRouteData(Route* r);
    void insertNodeLS(Node* U, Node* V);
    void swapNodeLS(Node* U, Node* V);
    void setVarsU(); void setVarsV();       
    double penExLoad(double l) const { return std::max(0.0, l - vehicleCap) * penCapLS; }
    double penExDur (double d) const { return std::max(0.0, d - durationLimit) * penDurLS; }
    bool exceedsCap(double load) const { return load > vehicleCap + MY_EPSILON; }
    
    bool move1(); bool move2(); bool move3();
    bool move4(); bool move5(); bool move6();
    bool move7(); bool move8(); bool move9();
    bool doSwapStar();
    double cheapInsertSimultRemoval(Node* U, Node* V, Node*& bestPos, std::vector<ThreeBestInsert>& insCache);
    void preprocessInsertions(Route* R1, Route* R2, std::vector<ThreeBestInsert>& insCache);

    void runVND();
    struct SolOutput { std::vector<std::vector<int>> routes; long long totalDist=0; bool feasible=true; double capExcess=0.0; };
    SolOutput exportSolution(); void writeSolution(const std::string& path, const SolOutput& s); void writeVRP(const std::string& path, const std::string& opDesc);
    void printAndVerify(const SolOutput& sol);
};

class BatchEngine : public CVRPEngine {
public:
    void run(const std::string& vrpFile, const std::string& solFile, const std::string& outSolFile, const std::string& outVrpFile, const std::string& batchEventsFile);
private:
    struct AddEvent { double x, y, demand; };
    std::vector<int> newNodeIdxs;
    void removeNodeFromSolution(int nodeId); void removeNodeFromProblem(int nodeId); void addNewNode(double x, double y, double demand); void loadSolutionWithSpares();
};

void CVRPEngine::parseVRP(const std::string& path) {
    std::ifstream in(path);
    if (!in.is_open()) throw std::string("Cannot open VRP file: " + path);
    std::string line, tok;
    int dimension = 0;
    while (std::getline(in, line)) {
        size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        size_t last = line.find_last_not_of(" \t\r\n");
        std::string cleaned = line.substr(first, (last - first + 1));
        if (cleaned == "NODE_COORD_SECTION") break;
        size_t colon = cleaned.find(':');
        if (colon != std::string::npos) {
            std::string key = cleaned.substr(0, colon);
            std::string val = cleaned.substr(colon + 1);
            size_t k_first = key.find_first_not_of(" \t");
            size_t k_last = key.find_last_not_of(" \t");
            if (k_first != std::string::npos) key = key.substr(k_first, (k_last - k_first + 1));
            size_t v_first = val.find_first_not_of(" \t");
            size_t v_last = val.find_last_not_of(" \t");
            if (v_first != std::string::npos) val = val.substr(v_first, (v_last - v_first + 1));
            if (key == "NAME") vrpName = val;
            else if (key == "COMMENT") vrpComment = val;
            else if (key == "TYPE") vrpType = val;
            else if (key == "DIMENSION") dimension = std::stoi(val);
            else if (key == "EDGE_WEIGHT_TYPE") edgeWeightType = val;
            else if (key == "CAPACITY") vehicleCap = std::stod(val);
            else if (key == "DISTANCE") durationLimit = std::stod(val);
        } else {
            std::istringstream ss(cleaned);
            std::string key;
            ss >> key;
            if (key == "DIMENSION") { ss >> dimension; }
            else if (key == "CAPACITY") { ss >> vehicleCap; }
            else if (key == "DISTANCE") { ss >> durationLimit; }
            else if (key == "EDGE_WEIGHT_TYPE") { ss >> edgeWeightType; }
            else if (key == "TYPE") { ss >> vrpType; }
        }
    }
    if (dimension <= 0)     throw std::string("DIMENSION not found in VRP file");
    if (vehicleCap <= 0)    throw std::string("CAPACITY not found in VRP file");

    nbClients = dimension - 1;  
    std::vector<double> xc(dimension), yc(dimension);
    for (int i = 0; i < dimension; i++) {
        int id; in >> id >> xc[i] >> yc[i];
    }
    in >> tok;
    if (tok != "DEMAND_SECTION") throw std::string("Expected DEMAND_SECTION, got: " + tok);
    std::vector<double> dem(dimension);
    for (int i = 0; i < dimension; i++) {
        int id; in >> id >> dem[i];
    }
    cli.resize(dimension); coordX.resize(dimension); coordY.resize(dimension);
    for (int i = 0; i < dimension; i++) {
        coordX[i] = static_cast<float>(xc[i]); coordY[i] = static_cast<float>(yc[i]);
        cli[i].demand = dem[i]; cli[i].serviceDuration = 0.0;
        cli[i].polarAngle = CircleSector::positive_mod(
            static_cast<int>(32768.0 * std::atan2(yc[i] - yc[0], xc[i] - xc[0]) / PI_VAL));
    }
    if (verbose) std::cerr << "[parse] VRP loaded: " << nbClients << " clients, capacity=" << vehicleCap << "\n";
}

void CVRPEngine::parseSolution(const std::string& path) {
    std::ifstream in(path);
    if (!in.is_open()) throw std::string("Cannot open SOL file: " + path);
    solRoutes.clear();
    std::string tok;
    in >> tok; 
    while (tok == "Route") {
        in >> tok; 
        std::string line;
        std::getline(in, line);
        std::istringstream ss(line);
        std::vector<int> route;
        int cust;
        while (ss >> cust) route.push_back(cust);
        if (!route.empty()) solRoutes.push_back(std::move(route));
        in >> tok; 
    }
    if (tok == "Cost") in >> solCost;
    if (verbose) std::cerr << "[parse] Solution loaded: " << solRoutes.size() << " routes\n";
}

__global__ void computeCorrelatedCostsKernel(
    const float* __restrict__ d_coordX, const float* __restrict__ d_coordY,   
    int N, int nbClients, int nbGran, int* d_topk) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nbClients) return;
    int i = idx + 1;   
    float xi = d_coordX[i];
    float yi = d_coordY[i];

    float topDist[NB_GRANULAR];
    int topIdx[NB_GRANULAR];
    for (int k = 0; k < nbGran; k++) { topDist[k] = 1.0e30f; topIdx[k]  = -1; }
    int maxPos = 0;  

    for (int j = 1; j <= nbClients; j++) {
        if (j == i) continue;
        float dx = xi - d_coordX[j]; float dy = yi - d_coordY[j];
        float dist = roundf(sqrtf(dx * dx + dy * dy));  
        if (dist < topDist[maxPos] || (dist == topDist[maxPos] && j < topIdx[maxPos])) {
            topDist[maxPos] = dist; topIdx[maxPos]  = j; maxPos = 0;
            for (int k = 1; k < nbGran; k++) {
                if (topDist[k] > topDist[maxPos] || (topDist[k] == topDist[maxPos] && topIdx[k] > topIdx[maxPos])) {
                    maxPos = k;
                }
            }
        }
    }
    int base = idx * nbGran;
    for (int k = 0; k < nbGran; k++) d_topk[base + k] = topIdx[k];
}

__global__ void computeRowMaxDistKernel(
    const float* __restrict__ d_coordX, const float* __restrict__ d_coordY, int N, float* d_rowMax) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float xi = d_coordX[i]; float yi = d_coordY[i]; float localMax = 0.0f;
    for (int j = 0; j < N; j++) {
        if (j == i) continue;
        float dx = xi - d_coordX[j]; float dy = yi - d_coordY[j];
        float dist = roundf(sqrtf(dx * dx + dy * dy));
        if (dist > localMax) localMax = dist;
    }
    d_rowMax[i] = localMax;
}

void CVRPEngine::computeCorrelated() {
    int nbGran = std::min(NB_GRANULAR, nbClients - 1);
    int N      = nbClients + 1;   
    if (nbGran <= 0 || nbClients <= 1) {
        correlated.assign(nbClients + 1, {});
        maxDist = 0; maxDemand = 0;
        if (nbClients >= 1) {
            maxDemand = cli[1].demand;
            for (int i = 0; i <= nbClients; i++)
                for (int j = 0; j <= nbClients; j++)
                    if (d(i, j) > maxDist) maxDist = d(i, j);
        }
        penCapLS = (maxDemand > 0) ? std::max(0.1, std::min(1000.0, maxDist / maxDemand)) : 1.0;
        penDurLS = 0.0;
        return;
    }

    float *d_coordX = nullptr, *d_coordY = nullptr;
    int   *d_topk   = nullptr;
    cudaCheckError(cudaMalloc(&d_coordX, N * sizeof(float)));
    cudaCheckError(cudaMalloc(&d_coordY, N * sizeof(float)));
    cudaCheckError(cudaMalloc(&d_topk,   nbClients * nbGran * sizeof(int)));
    cudaCheckError(cudaMemcpy(d_coordX, coordX.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheckError(cudaMemcpy(d_coordY, coordY.data(), N * sizeof(float), cudaMemcpyHostToDevice));

    int threadsPerBlock = 256;
    int blocks = (nbClients + threadsPerBlock - 1) / threadsPerBlock;
    computeCorrelatedCostsKernel<<<blocks, threadsPerBlock>>>(d_coordX, d_coordY, N, nbClients, nbGran, d_topk);
    cudaCheckError(cudaGetLastError()); cudaCheckError(cudaDeviceSynchronize());    

    std::vector<int> h_topk(nbClients * nbGran);
    cudaCheckError(cudaMemcpy(h_topk.data(), d_topk, nbClients * nbGran * sizeof(int), cudaMemcpyDeviceToHost));

    {
        thrust::device_vector<float> d_rowMax(N, 0.0f);
        int tpb  = 256; int blks = (N + tpb - 1) / tpb;
        computeRowMaxDistKernel<<<blks, tpb>>>(d_coordX, d_coordY, N, thrust::raw_pointer_cast(d_rowMax.data()));
        cudaCheckError(cudaGetLastError()); cudaCheckError(cudaDeviceSynchronize());
        maxDist = *thrust::max_element(d_rowMax.begin(), d_rowMax.end());
    }
    {
        std::vector<double> h_demands(nbClients);
        for (int i = 0; i < nbClients; i++) h_demands[i] = cli[i + 1].demand;
        thrust::device_vector<double> d_demands(h_demands.begin(), h_demands.end());
        maxDemand = *thrust::max_element(d_demands.begin(), d_demands.end());
    }

    cudaCheckError(cudaFree(d_coordX)); cudaCheckError(cudaFree(d_coordY)); cudaCheckError(cudaFree(d_topk));

    correlated.assign(nbClients + 1, {});
    std::vector<std::set<int>> sets(nbClients + 1);
    for (int idx = 0; idx < nbClients; idx++) {
        int i = idx + 1; int base = idx * nbGran;
        for (int k = 0; k < nbGran; k++) {
            int j = h_topk[base + k];
            if (j >= 1 && j <= nbClients) {    
                sets[i].insert(j); sets[j].insert(i);             
            }
        }
    }
    for (int i = 1; i <= nbClients; i++) correlated[i].assign(sets[i].begin(), sets[i].end());
    penCapLS = std::max(0.1, std::min(1000.0, maxDist / maxDemand));
    penDurLS = 0.0; 
}

void CVRPEngine::allocateLS(int numRouteSlots) {
    nbVehicles = numRouteSlots;
    nodesCli.resize(nbClients + 1);
    lsDepots.resize(nbVehicles);
    lsDepotsEnd.resize(nbVehicles);
    lsRoutes.resize(nbVehicles);
    cacheUintoV.assign(nbClients + 1, ThreeBestInsert());
    cacheVintoU.assign(nbClients + 1, ThreeBestInsert());
    for (int i = 0; i <= nbClients; i++) {
        nodesCli[i].cour = i; nodesCli[i].isDepot = false;
    }
    for (int r = 0; r < nbVehicles; r++) {
        lsRoutes[r].cour = r; lsRoutes[r].depot = &lsDepots[r];
        lsDepots[r].cour = 0; lsDepots[r].isDepot = true; lsDepots[r].route = &lsRoutes[r];
        lsDepotsEnd[r].cour = 0; lsDepotsEnd[r].isDepot = true; lsDepotsEnd[r].route = &lsRoutes[r];
    }
}

void CVRPEngine::updateRouteData(Route* myRoute) {
    int myplace = 0; double myload = 0.0, mytime = 0.0, myRev = 0.0, cumX = 0.0, cumY = 0.0;
    Node* mynode = myRoute->depot;
    mynode->position = 0; mynode->cumulatedLoad = 0.0;
    mynode->cumulatedTime = 0.0; mynode->cumulatedReversalDistance = 0.0;
    bool first = true;
    while (!mynode->isDepot || first) {
        mynode = mynode->next;
        myplace++; mynode->position = myplace;
        myload += cli[mynode->cour].demand;
        mytime += d(mynode->prev->cour, mynode->cour) + cli[mynode->cour].serviceDuration;
        myRev  += d(mynode->cour, mynode->prev->cour) - d(mynode->prev->cour, mynode->cour);
        mynode->cumulatedLoad = myload; mynode->cumulatedTime = mytime;
        mynode->cumulatedReversalDistance = myRev;
        if (!mynode->isDepot) {
            cumX += coordX[mynode->cour]; cumY += coordY[mynode->cour];
            if (first) myRoute->sector.initialize(cli[mynode->cour].polarAngle);
            else       myRoute->sector.extend(cli[mynode->cour].polarAngle);
        }
        first = false;
    }
    myRoute->duration = mytime; myRoute->load = myload;
    myRoute->penalty = penExDur(mytime) + penExLoad(myload);
    myRoute->nbCustomers = myplace - 1; myRoute->reversalDistance = myRev;
    myRoute->whenLastModified = nbMoves;
    if (myRoute->nbCustomers == 0) {
        myRoute->polarAngleBarycenter = 1.e30; emptyRoutes.insert(myRoute->cour);
    } else {
        myRoute->polarAngleBarycenter = std::atan2(cumY / myRoute->nbCustomers - coordY[0], cumX / myRoute->nbCustomers - coordX[0]);
        emptyRoutes.erase(myRoute->cour);
    }
    
    // NEW: Mark route as dirty whenever its structural layout changes
    myRoute->isDirty = true;
}

void CVRPEngine::insertNodeLS(Node* U, Node* V) {
    U->prev->next = U->next; U->next->prev = U->prev;
    V->next->prev = U; U->prev = V; U->next = V->next; V->next = U; U->route = V->route;
}

void CVRPEngine::swapNodeLS(Node* U, Node* V) {
    Node* vp = V->prev; Node* vs = V->next; Node* up = U->prev; Node* us = U->next;
    Route* rU = U->route; Route* rV = V->route;
    up->next = V; us->prev = V; vp->next = U; vs->prev = U;
    U->prev = vp; U->next = vs; V->prev = up; V->next = us;
    U->route = rV; V->route = rU;
}

void CVRPEngine::setVarsU() {
    routeU = nodeU->route; nodeX = nodeU->next; nXNext = nodeX->next->cour;
    nU = nodeU->cour; nUPrev = nodeU->prev->cour; nX = nodeX->cour;
    ldU = cli[nU].demand; svU = cli[nU].serviceDuration; ldX = cli[nX].demand; svX = cli[nX].serviceDuration;
}

void CVRPEngine::setVarsV() {
    routeV = nodeV->route; nodeY = nodeV->next; nYNext = nodeY->next->cour;
    nV = nodeV->cour; nVPrev = nodeV->prev->cour; nY = nodeY->cour;
    ldV = cli[nV].demand; svV = cli[nV].serviceDuration; ldY = cli[nY].demand; svY = cli[nY].serviceDuration;
    intraRoute = (routeU == routeV);
}

// ══════════════════════════════════════════════════════════════════════════════
//  Local Search Operators
// ══════════════════════════════════════════════════════════════════════════════

bool CVRPEngine::move1() {
    double costU = d(nUPrev, nX) - d(nUPrev, nU) - d(nU, nX);
    double costV = d(nV, nU) + d(nU, nY) - d(nV, nY);

    if (!intraRoute) {
        if (exceedsCap(routeV->load + ldU)) return false;
        if (costU + costV >= routeU->penalty + routeV->penalty) return false;
        costU += penExDur(routeU->duration + costU - svU) + penExLoad(routeU->load - ldU) - routeU->penalty;
        costV += penExDur(routeV->duration + costV + svU) + penExLoad(routeV->load + ldU) - routeV->penalty;
    }
    if (costU + costV > -MY_EPSILON) return false;
    if (nU == nY) return false;

    insertNodeLS(nodeU, nodeV);
    nbMoves++;
    searchCompleted = false;
    updateRouteData(routeU);
    if (!intraRoute) updateRouteData(routeV);
    return true;
}

bool CVRPEngine::move2() {
    double costU = d(nUPrev, nXNext) - d(nUPrev, nU) - d(nX, nXNext);
    double costV = d(nV, nU) + d(nX, nY) - d(nV, nY);

    if (!intraRoute) {
        if (exceedsCap(routeV->load + ldU + ldX)) return false;
        if (costU + costV >= routeU->penalty + routeV->penalty) return false;
        costU += penExDur(routeU->duration + costU - d(nU, nX) - svU - svX) + penExLoad(routeU->load - ldU - ldX) - routeU->penalty;
        costV += penExDur(routeV->duration + costV + d(nU, nX) + svU + svX) + penExLoad(routeV->load + ldU + ldX) - routeV->penalty;
    }
    if (costU + costV > -MY_EPSILON) return false;
    if (nodeU == nodeY || nodeV == nodeX || nodeX->isDepot) return false;

    insertNodeLS(nodeU, nodeV);
    insertNodeLS(nodeX, nodeU);
    nbMoves++;
    searchCompleted = false;
    updateRouteData(routeU);
    if (!intraRoute) updateRouteData(routeV);
    return true;
}

bool CVRPEngine::move3() {
    double costU = d(nUPrev, nXNext) - d(nUPrev, nU) - d(nU, nX) - d(nX, nXNext);
    double costV = d(nV, nX) + d(nX, nU) + d(nU, nY) - d(nV, nY);

    if (!intraRoute) {
        if (exceedsCap(routeV->load + ldU + ldX)) return false;
        if (costU + costV >= routeU->penalty + routeV->penalty) return false;
        costU += penExDur(routeU->duration + costU - svU - svX) + penExLoad(routeU->load - ldU - ldX) - routeU->penalty;
        costV += penExDur(routeV->duration + costV + svU + svX) + penExLoad(routeV->load + ldU + ldX) - routeV->penalty;
    }
    if (costU + costV > -MY_EPSILON) return false;
    if (nodeU == nodeY || nodeX == nodeV || nodeX->isDepot) return false;

    insertNodeLS(nodeX, nodeV);
    insertNodeLS(nodeU, nodeX);
    nbMoves++;
    searchCompleted = false;
    updateRouteData(routeU);
    if (!intraRoute) updateRouteData(routeV);
    return true;
}

bool CVRPEngine::move4() {
    double costU = d(nUPrev, nV) + d(nV, nX) - d(nUPrev, nU) - d(nU, nX);
    double costV = d(nVPrev, nU) + d(nU, nY) - d(nVPrev, nV) - d(nV, nY);

    if (!intraRoute) {
        if (exceedsCap(routeU->load + ldV - ldU) || exceedsCap(routeV->load + ldU - ldV)) return false;
        if (costU + costV >= routeU->penalty + routeV->penalty) return false;
        costU += penExDur(routeU->duration + costU + svV - svU) + penExLoad(routeU->load + ldV - ldU) - routeU->penalty;
        costV += penExDur(routeV->duration + costV - svV + svU) + penExLoad(routeV->load + ldU - ldV) - routeV->penalty;
    }
    if (costU + costV > -MY_EPSILON) return false;
    if (nU == nVPrev || nU == nY) return false;

    swapNodeLS(nodeU, nodeV);
    nbMoves++;
    searchCompleted = false;
    updateRouteData(routeU);
    if (!intraRoute) updateRouteData(routeV);
    return true;
}

bool CVRPEngine::move5() {
    double costU = d(nUPrev, nV) + d(nV, nXNext) - d(nUPrev, nU) - d(nX, nXNext);
    double costV = d(nVPrev, nU) + d(nX, nY) - d(nVPrev, nV) - d(nV, nY);

    if (!intraRoute) {
        if (exceedsCap(routeU->load + ldV - ldU - ldX) || exceedsCap(routeV->load + ldU + ldX - ldV)) return false;
        if (costU + costV >= routeU->penalty + routeV->penalty) return false;
        costU += penExDur(routeU->duration + costU - d(nU, nX) + svV - svU - svX) + penExLoad(routeU->load + ldV - ldU - ldX) - routeU->penalty;
        costV += penExDur(routeV->duration + costV + d(nU, nX) - svV + svU + svX) + penExLoad(routeV->load + ldU + ldX - ldV) - routeV->penalty;
    }
    if (costU + costV > -MY_EPSILON) return false;
    if (nodeU == nodeV->prev || nodeX == nodeV->prev || nodeU == nodeY || nodeX->isDepot) return false;

    swapNodeLS(nodeU, nodeV);
    insertNodeLS(nodeX, nodeU);
    nbMoves++;
    searchCompleted = false;
    updateRouteData(routeU);
    if (!intraRoute) updateRouteData(routeV);
    return true;
}

bool CVRPEngine::move6() {
    double costU = d(nUPrev, nV) + d(nY, nXNext) - d(nUPrev, nU) - d(nX, nXNext);
    double costV = d(nVPrev, nU) + d(nX, nYNext) - d(nVPrev, nV) - d(nY, nYNext);

    if (!intraRoute) {
        if (exceedsCap(routeU->load + ldV + ldY - ldU - ldX) || exceedsCap(routeV->load + ldU + ldX - ldV - ldY)) return false;
        if (costU + costV >= routeU->penalty + routeV->penalty) return false;
        costU += penExDur(routeU->duration + costU - d(nU, nX) + d(nV, nY) + svV + svY - svU - svX) + penExLoad(routeU->load + ldV + ldY - ldU - ldX) - routeU->penalty;
        costV += penExDur(routeV->duration + costV + d(nU, nX) - d(nV, nY) - svV - svY + svU + svX) + penExLoad(routeV->load + ldU + ldX - ldV - ldY) - routeV->penalty;
    }
    if (costU + costV > -MY_EPSILON) return false;
    if (nodeX->isDepot || nodeY->isDepot || nodeY == nodeU->prev || nodeU == nodeY || nodeX == nodeV || nodeV == nodeX->next) return false;

    swapNodeLS(nodeU, nodeV);
    swapNodeLS(nodeX, nodeY);
    nbMoves++;
    searchCompleted = false;
    updateRouteData(routeU);
    if (!intraRoute) updateRouteData(routeV);
    return true;
}

bool CVRPEngine::move7() {
    if (nodeU->position > nodeV->position) return false;

    double cost = d(nU, nV) + d(nX, nY) - d(nU, nX) - d(nV, nY) + nodeV->cumulatedReversalDistance - nodeX->cumulatedReversalDistance;

    if (cost > -MY_EPSILON) return false;
    if (nodeU->next == nodeV) return false;

    Node* num = nodeX->next;
    nodeX->prev = num;
    nodeX->next = nodeY;

    while (num != nodeV) {
        Node* tmp = num->next;
        num->next = num->prev;
        num->prev = tmp;
        num = tmp;
    }
    nodeV->next = nodeV->prev;
    nodeV->prev = nodeU;
    nodeU->next = nodeV;
    nodeY->prev = nodeX;

    nbMoves++;
    searchCompleted = false;
    updateRouteData(routeU);
    return true;
}

bool CVRPEngine::move8() {
    double cost = d(nU, nV) + d(nX, nY) - d(nU, nX) - d(nV, nY) + nodeV->cumulatedReversalDistance + routeU->reversalDistance - nodeX->cumulatedReversalDistance - routeU->penalty - routeV->penalty;

    if (cost >= 0) return false;

    double newLoadA = nodeU->cumulatedLoad + nodeV->cumulatedLoad;
    double newLoadB = routeU->load + routeV->load - nodeU->cumulatedLoad - nodeV->cumulatedLoad;
    if (exceedsCap(newLoadA) || exceedsCap(newLoadB)) return false;

    cost += penExDur(nodeU->cumulatedTime + nodeV->cumulatedTime + nodeV->cumulatedReversalDistance + d(nU, nV))
          + penExDur(routeU->duration - nodeU->cumulatedTime - d(nU, nX) + routeU->reversalDistance - nodeX->cumulatedReversalDistance + routeV->duration - nodeV->cumulatedTime - d(nV, nY) + d(nX, nY))
          + penExLoad(newLoadA) + penExLoad(newLoadB);

    if (cost > -MY_EPSILON) return false;

    Node* depU    = routeU->depot;
    Node* depV    = routeV->depot;
    Node* depUFin = depU->prev;
    Node* depVFin = depV->prev;
    Node* depVS   = depV->next;

    Node* xx = nodeX;
    while (!xx->isDepot) {
        Node* tmp = xx->next;
        xx->next  = xx->prev;
        xx->prev  = tmp;
        xx->route = routeV;
        xx = tmp;
    }
    Node* vv = nodeV;
    while (!vv->isDepot) {
        Node* tmp = vv->prev;
        vv->prev  = vv->next;
        vv->next  = tmp;
        vv->route = routeU;
        vv = tmp;
    }

    nodeU->next = nodeV;  nodeV->prev = nodeU;
    nodeX->next = nodeY;  nodeY->prev = nodeX;

    if (nodeX->isDepot) {
        depUFin->next = depU;
        depUFin->prev = depVS;
        depUFin->prev->next = depUFin;
        depV->next = nodeY;
        nodeY->prev = depV;
    } else if (nodeV->isDepot) {
        depV->next = depUFin->prev;
        depV->next->prev = depV;
        depV->prev = depVFin;
        depUFin->prev = nodeU;
        nodeU->next = depUFin;
    } else {
        depV->next = depUFin->prev;
        depV->next->prev = depV;
        depUFin->prev = depVS;
        depUFin->prev->next = depUFin;
    }

    nbMoves++;
    searchCompleted = false;
    updateRouteData(routeU);
    updateRouteData(routeV);
    return true;
}

bool CVRPEngine::move9() {
    double cost = d(nU, nY) + d(nV, nX) - d(nU, nX) - d(nV, nY) - routeU->penalty - routeV->penalty;

    if (cost >= 0) return false;

    double newLoadA = nodeU->cumulatedLoad + routeV->load - nodeV->cumulatedLoad;
    double newLoadB = nodeV->cumulatedLoad + routeU->load - nodeU->cumulatedLoad;
    if (exceedsCap(newLoadA) || exceedsCap(newLoadB)) return false;

    cost += penExDur(nodeU->cumulatedTime + routeV->duration - nodeV->cumulatedTime - d(nV, nY) + d(nU, nY))
          + penExDur(routeU->duration - nodeU->cumulatedTime - d(nU, nX) + nodeV->cumulatedTime + d(nV, nX))
          + penExLoad(newLoadA) + penExLoad(newLoadB);

    if (cost > -MY_EPSILON) return false;

    Node* depU    = routeU->depot;
    Node* depV    = routeV->depot;
    Node* depUFin = depU->prev;
    Node* depVFin = depV->prev;
    Node* depUpred = depUFin->prev;

    Node* count = nodeY;
    while (!count->isDepot) { count->route = routeU; count = count->next; }
    count = nodeX;
    while (!count->isDepot) { count->route = routeV; count = count->next; }

    nodeU->next = nodeY;  nodeY->prev = nodeU;
    nodeV->next = nodeX;  nodeX->prev = nodeV;

    if (nodeX->isDepot) {
        depUFin->prev = depVFin->prev;
        depUFin->prev->next = depUFin;
        nodeV->next = depVFin;
        depVFin->prev = nodeV;
    } else {
        depUFin->prev = depVFin->prev;
        depUFin->prev->next = depUFin;
        depVFin->prev = depUpred;
        depVFin->prev->next = depVFin;
    }

    nbMoves++;
    searchCompleted = false;
    updateRouteData(routeU);
    updateRouteData(routeV);
    return true;
}

// ══════════════════════════════════════════════════════════════════════════════
//  SWAP* Engine
// ══════════════════════════════════════════════════════════════════════════════

void CVRPEngine::preprocessInsertions(Route* R1, Route* R2, std::vector<ThreeBestInsert>& insCache) {
    // Dynamic spatial threshold: 4x average edge length of Route R2
    double maxInsertDist = (R2->nbCustomers > 0) ? (R2->duration / R2->nbCustomers) * 2 : 1e30;

    for (Node* U = R1->depot->next; !U->isDepot; U = U->next) {
        U->deltaRemoval = d(U->prev->cour, U->next->cour) - d(U->prev->cour, U->cour) - d(U->cour, U->next->cour);
        insCache[U->cour].reset();
        
        // Always retain depot as a baseline fallback
        insCache[U->cour].bestCost[0] = d(0, U->cour) + d(U->cour, R2->depot->next->cour) - d(0, R2->depot->next->cour);
        insCache[U->cour].bestLocation[0] = R2->depot;

        for (Node* V = R2->depot->next; !V->isDepot; V = V->next) {
            
            // SPATIAL PRUNING: Skip nodes that are too far apart
            if (d(U->cour, V->cour) > maxInsertDist) continue;

            float dc = d(V->cour, U->cour) + d(U->cour, V->next->cour) - d(V->cour, V->next->cour);
            insCache[U->cour].compareAndAdd(dc, V);
        }
    }
}

double CVRPEngine::cheapInsertSimultRemoval(
        Node* U, Node* V, Node*& bestPos, std::vector<ThreeBestInsert>& insCache) {
    ThreeBestInsert* bi = &insCache[U->cour];
    bool found = false;

    bestPos = bi->bestLocation[0];
    double bestCost = bi->bestCost[0];
    found = (bestPos != V && bestPos->next != V);
    if (!found && bi->bestLocation[1] != nullptr) {
        bestPos  = bi->bestLocation[1];
        bestCost = bi->bestCost[1];
        found = (bestPos != V && bestPos->next != V);
        if (!found && bi->bestLocation[2] != nullptr) {
            bestPos  = bi->bestLocation[2];
            bestCost = bi->bestCost[2];
            found = true;
        }
    }

    double dc = d(V->prev->cour, U->cour) + d(U->cour, V->next->cour) - d(V->prev->cour, V->next->cour);
    if (!found || dc < bestCost) {
        bestPos  = V->prev;
        bestCost = dc;
    }
    return bestCost;
}

bool CVRPEngine::doSwapStar() {
    SwapStarElement best;

    preprocessInsertions(routeU, routeV, cacheUintoV);
    preprocessInsertions(routeV, routeU, cacheVintoU);

    // Dynamic distance threshold for Route V's nodes
    double thresholdV = (routeV->nbCustomers > 0) ? (routeV->duration / routeV->nbCustomers) * 2 : 1e30;

    for (nodeU = routeU->depot->next; !nodeU->isDepot; nodeU = nodeU->next) {
        for (nodeV = routeV->depot->next; !nodeV->isDepot; nodeV = nodeV->next) {
            
            // SPATIAL PRUNING: Skip evaluation if U and V are too far apart
            if (d(nodeU->cour, nodeV->cour) > thresholdV) continue;

            double newLoadU = routeU->load + cli[nodeV->cour].demand - cli[nodeU->cour].demand;
            double newLoadV = routeV->load + cli[nodeU->cour].demand - cli[nodeV->cour].demand;
            if (exceedsCap(newLoadU) || exceedsCap(newLoadV)) continue;
            
            double dpU = penExLoad(newLoadU) - routeU->penalty;
            double dpV = penExLoad(newLoadV) - routeV->penalty;
            
            if (dpU + nodeU->deltaRemoval + dpV + nodeV->deltaRemoval <= 0) {
                SwapStarElement el;
                el.U = nodeU;  el.V = nodeV;

                double extraV = cheapInsertSimultRemoval(nodeU, nodeV, el.bestPositionU, cacheUintoV);
                double extraU = cheapInsertSimultRemoval(nodeV, nodeU, el.bestPositionV, cacheVintoU);
                el.moveCost = dpU + nodeU->deltaRemoval + extraU
                            + dpV + nodeV->deltaRemoval + extraV
                            + penExDur(routeU->duration + nodeU->deltaRemoval + extraU + cli[nodeV->cour].serviceDuration - cli[nodeU->cour].serviceDuration)
                            + penExDur(routeV->duration + nodeV->deltaRemoval + extraV - cli[nodeV->cour].serviceDuration + cli[nodeU->cour].serviceDuration);

                if (el.moveCost < best.moveCost) {
                    best = el;
                    
                    // 🚀 EARLY EXIT (Greedy Break): If we find a strongly profitable move, execute immediately
                    if (best.moveCost < -5.0) {
                        goto APPLY_SWAP_STAR;
                    }
                }
            }
        }
    }

    // Single node transfer loops (U to V's route only, or V to U's route only)
    for (nodeU = routeU->depot->next; !nodeU->isDepot; nodeU = nodeU->next) {
        if (exceedsCap(routeV->load + cli[nodeU->cour].demand)) continue;
        SwapStarElement el;
        el.U = nodeU;
        el.bestPositionU = cacheUintoV[nodeU->cour].bestLocation[0];
        double ddU = d(nodeU->prev->cour, nodeU->next->cour) - d(nodeU->prev->cour, nodeU->cour) - d(nodeU->cour, nodeU->next->cour);
        double ddV = cacheUintoV[nodeU->cour].bestCost[0];
        el.moveCost = ddU + ddV
            + penExLoad(routeU->load - cli[nodeU->cour].demand) - routeU->penalty
            + penExLoad(routeV->load + cli[nodeU->cour].demand) - routeV->penalty
            + penExDur(routeU->duration + ddU - cli[nodeU->cour].serviceDuration)
            + penExDur(routeV->duration + ddV + cli[nodeU->cour].serviceDuration);
        if (el.moveCost < best.moveCost) {
            best = el;
            if (best.moveCost < -5.0) goto APPLY_SWAP_STAR;
        }
    }

    for (nodeV = routeV->depot->next; !nodeV->isDepot; nodeV = nodeV->next) {
        if (exceedsCap(routeU->load + cli[nodeV->cour].demand)) continue;
        SwapStarElement el;
        el.V = nodeV;
        el.bestPositionV = cacheVintoU[nodeV->cour].bestLocation[0];
        double ddU = cacheVintoU[nodeV->cour].bestCost[0];
        double ddV = d(nodeV->prev->cour, nodeV->next->cour) - d(nodeV->prev->cour, nodeV->cour) - d(nodeV->cour, nodeV->next->cour);
        el.moveCost = ddU + ddV
            + penExLoad(routeU->load + cli[nodeV->cour].demand) - routeU->penalty
            + penExLoad(routeV->load - cli[nodeV->cour].demand) - routeV->penalty
            + penExDur(routeU->duration + ddU + cli[nodeV->cour].serviceDuration)
            + penExDur(routeV->duration + ddV - cli[nodeV->cour].serviceDuration);
        if (el.moveCost < best.moveCost) {
            best = el;
            if (best.moveCost < -5.0) goto APPLY_SWAP_STAR;
        }
    }

APPLY_SWAP_STAR:

    if (best.moveCost > -MY_EPSILON) return false;

    if (best.bestPositionU != nullptr) insertNodeLS(best.U, best.bestPositionU);
    if (best.bestPositionV != nullptr) insertNodeLS(best.V, best.bestPositionV);
    nbMoves++;
    searchCompleted = false;
    updateRouteData(routeU);
    updateRouteData(routeV);
    return true;
}

// ══════════════════════════════════════════════════════════════════════════════
//  The Profiling VND Loop
// ══════════════════════════════════════════════════════════════════════════════

void CVRPEngine::runVND() {
    std::vector<int> orderNodes(nbClients); std::iota(orderNodes.begin(), orderNodes.end(), 1); 
    std::vector<int> orderRoutes(nbVehicles); std::iota(orderRoutes.begin(), orderRoutes.end(), 0);
    std::shuffle(orderNodes.begin(), orderNodes.end(), rng); std::shuffle(orderRoutes.begin(), orderRoutes.end(), rng);
    for (int i = 1; i <= nbClients; i++) if (rng() % NB_GRANULAR == 0) std::shuffle(correlated[i].begin(), correlated[i].end(), rng);
    
    // Initialize Metrics
    metrics.resize(11);
    metrics[0].name = "SWAP*";
    for(int i=1; i<=9; i++) metrics[i].name = "Move " + std::to_string(i);
    metrics[10].name = "setVars U/V";

    // ─── PROFILING LAMBDA (Records cost and time delta precisely) ────────────
    auto profileMove = [&](int mIdx, auto moveFunc) {
        metrics[mIdx].attempts++;
        auto tStart = std::chrono::high_resolution_clock::now();
        
        // Cost before move (Distance + Penalty)
        double costBefore = routeU->duration + routeU->penalty;
        if (routeV && routeU != routeV) costBefore += (routeV->duration + routeV->penalty);

        bool success = moveFunc();

        auto tEnd = std::chrono::high_resolution_clock::now();
        metrics[mIdx].time_spent_ms += std::chrono::duration<double, std::milli>(tEnd - tStart).count();

        if (success) {
            metrics[mIdx].successes++;
            double costAfter = routeU->duration + routeU->penalty;
            if (routeV && routeU != routeV) costAfter += (routeV->duration + routeV->penalty);
            metrics[mIdx].cost_yield += (costBefore - costAfter);
        }
        return success;
    };
    // ─────────────────────────────────────────────────────────────────────────

    searchCompleted = false; int totalMovesBefore = nbMoves;
    int totalLoops = 0; // Track iterations to local minimum

    // NEW: Initialize the Overlap Matrix and Lazy Updater Lambda
    std::vector<std::vector<bool>> overlapMatrix(nbVehicles, std::vector<bool>(nbVehicles, false));
    
    auto refreshDirtyRouteInMatrix = [&](int rIdx) {
        if (!lsRoutes[rIdx].isDirty) return;
        for (int other = 0; other < nbVehicles; other++) {
            if (rIdx == other) continue;
            bool overlaps = CircleSector::overlap(lsRoutes[rIdx].sector, lsRoutes[other].sector);
            overlapMatrix[rIdx][other] = overlaps;
            overlapMatrix[other][rIdx] = overlaps; // Mirror for O(1) lookups
        }
        lsRoutes[rIdx].isDirty = false;
    };

    for (int loopID = 0; !searchCompleted; loopID++) {
        if (loopID > 1) searchCompleted = true;
        totalLoops++;

        for (int posU = 0; posU < nbClients; posU++) {
            nodeU = &nodesCli[orderNodes[posU]]; int lastTest = nodeU->whenLastTestedRI; nodeU->whenLastTestedRI = nbMoves;
            for (int posV = 0; posV < static_cast<int>(correlated[nodeU->cour].size()); posV++) {
                nodeV = &nodesCli[correlated[nodeU->cour][posV]];
                if (loopID == 0 || std::max(nodeU->route->whenLastModified, nodeV->route->whenLastModified) > lastTest) {
                    // --- PROFILE SETVARS ---
                    metrics[10].attempts++;
                    auto tStartVars = std::chrono::high_resolution_clock::now();
                    
                    setVarsU();
                    setVarsV();
                    
                    auto tEndVars = std::chrono::high_resolution_clock::now();
                    metrics[10].time_spent_ms += std::chrono::duration<double, std::milli>(tEndVars - tStartVars).count();
                    
                    // Profile Moves 1-9
                    if (profileMove(1, [&](){ return move1(); })) continue;
                    if (profileMove(2, [&](){ return move2(); })) continue;
                    if (profileMove(3, [&](){ return move3(); })) continue;
                    if (nU <= nV && profileMove(4, [&](){ return move4(); })) continue;
                    if (profileMove(5, [&](){ return move5(); })) continue;
                    if (nU <= nV && profileMove(6, [&](){ return move6(); })) continue;
                    if (intraRoute && profileMove(7, [&](){ return move7(); })) continue;
                    if (!intraRoute && profileMove(8, [&](){ return move8(); })) continue;
                    if (!intraRoute && profileMove(9, [&](){ return move9(); })) continue;

                    if (nodeV->prev->isDepot) {
                        nodeV = nodeV->prev; setVarsV();
                        if (profileMove(1, [&](){ return move1(); })) continue;
                        if (profileMove(2, [&](){ return move2(); })) continue;
                        if (profileMove(3, [&](){ return move3(); })) continue;
                        if (!intraRoute && profileMove(8, [&](){ return move8(); })) continue;
                        if (!intraRoute && profileMove(9, [&](){ return move9(); })) continue;
                    }
                }
            }
        }
        
        // NEW: Batch update dirty routes dynamically exactly before SWAP*
        for (int r = 0; r < nbVehicles; r++) {
            refreshDirtyRouteInMatrix(r);
        }

        for (int rU = 0; rU < nbVehicles; rU++) {
            routeU = &lsRoutes[orderRoutes[rU]]; int lastSS = routeU->whenLastTestedSWAPStar; routeU->whenLastTestedSWAPStar = nbMoves;
            for (int rV = 0; rV < nbVehicles; rV++) {
                routeV = &lsRoutes[orderRoutes[rV]];
                if (routeU->nbCustomers > 0 && routeV->nbCustomers > 0 && routeU->cour < routeV->cour && (loopID == 0 || std::max(routeU->whenLastModified, routeV->whenLastModified) > lastSS)) {
                    
                    // NEW: O(1) Matrix Lookup replaces CircleSector::overlap function
                    if (overlapMatrix[routeU->cour][routeV->cour]) { 
                        
                        metrics[0].attempts++;
                        auto tStart = std::chrono::high_resolution_clock::now();
                        
                        double costBefore = routeU->duration + routeU->penalty + routeV->duration + routeV->penalty;
                        bool success = doSwapStar();
                        
                        if (success) {
                            metrics[0].successes++;
                            double costAfter = routeU->duration + routeU->penalty + routeV->duration + routeV->penalty;
                            metrics[0].cost_yield += (costBefore - costAfter);
                            
                            // NEW: Immediately correct matrix footprints since SWAP* modified these exact two routes mid-loop
                            refreshDirtyRouteInMatrix(routeU->cour);
                            refreshDirtyRouteInMatrix(routeV->cour);
                        }
                        
                        auto tEnd = std::chrono::high_resolution_clock::now();
                        metrics[0].time_spent_ms += std::chrono::duration<double, std::milli>(tEnd - tStart).count();
                    }
                }
            }
        }
    }
    
    // ─── Print Performance Metrics Table ─────────────────────────────────────
    std::cout << "\n========================================================================\n";
    std::cout << "                        VND OPERATOR PROFILING                          \n";
    std::cout << "========================================================================\n";
    std::cout << std::left << std::setw(12) << "Operator" 
              << std::right << std::setw(12) << "Attempts"
              << std::setw(12) << "Successes" 
              << std::setw(15) << "Yield (Dist)" 
              << std::setw(15) << "Time (ms)" << "\n";
    std::cout << "------------------------------------------------------------------------\n";
    for(int i=0; i<=10; i++) {
        std::cout << std::left << std::setw(12) << metrics[i].name 
                  << std::right << std::setw(12) << metrics[i].attempts 
                  << std::setw(12) << metrics[i].successes 
                  << std::setw(15) << std::fixed << std::setprecision(2) << metrics[i].cost_yield
                  << std::setw(15) << std::fixed << std::setprecision(2) << metrics[i].time_spent_ms << "\n";
    }
    std::cout << "------------------------------------------------------------------------\n";
    std::cout << "VND Iterations to Local Minimum: " << totalLoops << "\n";
    std::cout << "Total Improving Moves Applied:   " << (nbMoves - totalMovesBefore) << "\n";
    std::cout << "========================================================================\n\n";
    // ─────────────────────────────────────────────────────────────────────────
}

CVRPEngine::SolOutput CVRPEngine::exportSolution() {
    SolOutput sol; std::vector<std::pair<double,int>> angles;
    for (int r = 0; r < nbVehicles; r++) angles.emplace_back(lsRoutes[r].polarAngleBarycenter, r);
    std::sort(angles.begin(), angles.end());
    double totalDist = 0.0; double totalCapEx = 0.0;
    for (int r = 0; r < nbVehicles; r++) {
        int ri = angles[r].second; std::vector<int> route; Node* nd = lsDepots[ri].next;
        while (!nd->isDepot) { route.push_back(nd->cour); nd = nd->next; }
        if (!route.empty()) {
            double rd = d(0, route[0]); double rl = cli[route[0]].demand;
            for (int i = 1; i < static_cast<int>(route.size()); i++) { rd += d(route[i-1], route[i]); rl += cli[route[i]].demand; }
            rd += d(route.back(), 0); totalDist += rd;
            if (rl > vehicleCap) totalCapEx += rl - vehicleCap;
            sol.routes.push_back(std::move(route));
        }
    }
    sol.totalDist = static_cast<long long>(std::round(totalDist)); sol.capExcess = totalCapEx; sol.feasible = (totalCapEx < MY_EPSILON);
    return sol;
}

void CVRPEngine::writeSolution(const std::string& path, const SolOutput& sol) {
    std::ofstream out(path);
    if (!out.is_open()) throw std::string("Cannot open output file: " + path);
    for (int r = 0; r < static_cast<int>(sol.routes.size()); r++) {
        out << "Route #" << (r + 1) << ":";
        for (int c : sol.routes[r]) out << " " << c;
        out << "\n";
    }
    out << "Cost " << sol.totalDist << "\n";
    out.close();
}

void CVRPEngine::writeVRP(const std::string& path, const std::string& opDesc) {
    std::ofstream out(path);
    if (!out.is_open()) throw std::string("Cannot open output VRP file: " + path);
    out << "NAME : " << vrpName << "-updated\nCOMMENT : " << vrpComment << " (" << opDesc << ")\nTYPE : " << vrpType << "\nDIMENSION : " << (nbClients + 1) << "\nEDGE_WEIGHT_TYPE : " << edgeWeightType << "\nCAPACITY : " << vehicleCap << "\n";
    if (durationLimit < 1.e29) out << "DISTANCE : " << durationLimit << "\n";
    out << "NODE_COORD_SECTION\n";
    for (int i = 0; i <= nbClients; i++) out << " " << (i + 1) << " " << static_cast<int>(std::round(coordX[i])) << " " << static_cast<int>(std::round(coordY[i])) << "\n";
    out << "DEMAND_SECTION\n";
    for (int i = 0; i <= nbClients; i++) out << (i + 1) << " " << static_cast<int>(std::round(cli[i].demand)) << "\n";
    out << "DEPOT_SECTION\n 1\n -1\nEOF\n";
    out.close();
}

void CVRPEngine::printAndVerify(const SolOutput& sol) {
    if (verbose) {
        std::cerr << "[done]  Routes: " << sol.routes.size() << "  Cost: " << sol.totalDist << "  Feasible: " << (sol.feasible ? "YES" : "NO");
        if (!sol.feasible) std::cerr << "  (cap excess=" << sol.capExcess << ")";
        std::cerr << "\n";
    }
}


// ══════════════════════════════════════════════════════════════════════════════
//  BatchEngine Implementation 
// ══════════════════════════════════════════════════════════════════════════════

void BatchEngine::removeNodeFromSolution(int nodeId) {
    bool found = false;
    for (int r = 0; r < static_cast<int>(solRoutes.size()); r++) {
        auto& route = solRoutes[r];
        for (auto it = route.begin(); it != route.end(); ++it) {
            if (*it == nodeId) {
                route.erase(it);
                found = true;
                break;
            }
        }
        if (found) {
            if (route.empty()) solRoutes.erase(solRoutes.begin() + r);
            break;
        }
    }
    if (!found) throw std::string("Node " + std::to_string(nodeId) + " not found in any route of the solution");
}

void BatchEngine::removeNodeFromProblem(int nodeId) {
    for (auto& route : solRoutes) {
        for (auto& c : route) if (c > nodeId) c--;
    }
    cli.erase(cli.begin() + nodeId);
    coordX.erase(coordX.begin() + nodeId);
    coordY.erase(coordY.begin() + nodeId);
    nbClients--;
}

void BatchEngine::addNewNode(double x, double y, double demand) {
    nbClients++;
    newNodeIdxs.push_back(nbClients);
    Client c; c.demand = demand; c.serviceDuration = 0.0;
    c.polarAngle = CircleSector::positive_mod(static_cast<int>(32768.0 * std::atan2(y - coordY[0], x - coordX[0]) / PI_VAL));
    cli.push_back(c);
    coordX.push_back(x);
    coordY.push_back(y);
}

void BatchEngine::loadSolutionWithSpares() {
    emptyRoutes.clear();
    nbMoves = 0;
    
    // 1. Wire EVERY allocated route as a valid empty loop first to prevent pointer crashes
    for (int r = 0; r < nbVehicles; r++) {
        Node* dep = &lsDepots[r]; Node* depEnd = &lsDepotsEnd[r];
        dep->prev = depEnd; depEnd->next = dep;
        
        // If it's an existing route from the solution file, populate it
        if (r < static_cast<int>(solRoutes.size()) && !solRoutes[r].empty()) {
            Node* cur = &nodesCli[solRoutes[r][0]];
            cur->route = &lsRoutes[r]; cur->prev = dep; dep->next = cur;
            for (int i = 1; i < static_cast<int>(solRoutes[r].size()); i++) {
                Node* pred = cur;
                cur = &nodesCli[solRoutes[r][i]];
                cur->prev = pred; pred->next = cur; cur->route = &lsRoutes[r];
            }
            cur->next = depEnd; depEnd->prev = cur;
        } else {
            dep->next = depEnd; depEnd->prev = dep; 
        }
        updateRouteData(&lsRoutes[r]);
        lsRoutes[r].whenLastTestedSWAPStar = -1;
    }

// 2. STRICT NEW-ROUTE PACKING LOGIC
    // --- SPATIAL SORTING ---
    std::sort(newNodeIdxs.begin(), newNodeIdxs.end(), [this](int a, int b) {
        return cli[a].polarAngle < cli[b].polarAngle;
    });
    // -----------------------

    // Start packing at the first available empty route (after existing solRoutes)
    int currentNewRoute = static_cast<int>(solRoutes.size());

    for (int newIdx : newNodeIdxs) {
        Node* nn = &nodesCli[newIdx];
        double dem = cli[newIdx].demand;
        
        // If the current new route is full, seal it and open the next empty truck
        if (lsRoutes[currentNewRoute].load + dem > vehicleCap + MY_EPSILON) {
            currentNewRoute++;
            // Safety check to ensure we don't exceed allocated routes
            if (currentNewRoute >= nbVehicles) {
                std::cerr << "CRITICAL ERROR: Exceeded allocated vehicles during strict packing.\n";
                std::exit(EXIT_FAILURE);
            }
        }
        
        Node* depEnd = &lsDepotsEnd[currentNewRoute]; 
        Node* lastNode = depEnd->prev;
        
        // Insert the node at the end of the current new route
        lastNode->next = nn; 
        nn->prev = lastNode;
        nn->next = depEnd; 
        depEnd->prev = nn;
        nn->route = &lsRoutes[currentNewRoute];
        
        updateRouteData(&lsRoutes[currentNewRoute]);
        lsRoutes[currentNewRoute].whenLastTestedSWAPStar = -1;
    }

    // Init tracking
    for (int i = 1; i <= nbClients; i++) nodesCli[i].whenLastTestedRI = -1;
} // <--- MAKE SURE THIS BRACE IS INCLUDED!

void BatchEngine::run(const std::string& vrpFile,
                      const std::string& solFile,
                      const std::string& outSolFile,
                      const std::string& outVrpFile,
                      const std::string& batchEventsFile) {
    
    auto t_start = std::chrono::high_resolution_clock::now();
    
    parseVRP(vrpFile);
    parseSolution(solFile);

    auto t_parse = std::chrono::high_resolution_clock::now();

    std::vector<int> delIds;
    std::vector<AddEvent> addEvents;
    
    std::ifstream batchFile(batchEventsFile);
    if (!batchFile.is_open()) throw std::string("Cannot open batch events file: " + batchEventsFile);
    
    std::string action;
    while (batchFile >> action) {
        if (action == "ADD") {
            AddEvent e; batchFile >> e.x >> e.y >> e.demand;
            addEvents.push_back(e);
        } else if (action == "DEL") {
            int id; batchFile >> id;
            delIds.push_back(id);
        }
    }

    std::sort(delIds.rbegin(), delIds.rend());
    delIds.erase(std::unique(delIds.begin(), delIds.end()), delIds.end());

    for (int delId : delIds) {
        if (delId < 1 || delId > nbClients) throw std::string("Invalid node ID " + std::to_string(delId));
        if (verbose) std::cerr << "[delete] Splicing node " << delId << "\n";
        removeNodeFromSolution(delId);
        removeNodeFromProblem(delId);
    }

    newNodeIdxs.clear();
    for (const auto& ev : addEvents) addNewNode(ev.x, ev.y, ev.demand);

    auto t_events = std::chrono::high_resolution_clock::now();

    computeCorrelated();
    
    auto t_corr = std::chrono::high_resolution_clock::now();
    
    allocateLS(static_cast<int>(solRoutes.size()) + addEvents.size());
    loadSolutionWithSpares();

    auto t_load = std::chrono::high_resolution_clock::now();

    if (verbose) std::cerr << "[vnd]   Starting Unified Batch Variable Neighbourhood Descent...\n";
    runVND();

    auto t_vnd = std::chrono::high_resolution_clock::now();

    auto sol = exportSolution();
    printAndVerify(sol);
    writeSolution(outSolFile, sol);
    writeVRP(outVrpFile, "Batch updated (" + std::to_string(addEvents.size()) + " added, " + std::to_string(delIds.size()) + " removed)");

    auto t_end = std::chrono::high_resolution_clock::now();

    if (timecheck || verbose) {
        std::cerr << "\n========================================================================\n";
        std::cerr << "                      EXECUTION TIME BREAKDOWN                          \n";
        std::cerr << "========================================================================\n";
        std::cerr << std::left << std::setw(30) << "Step" << "Time (ms)\n";
        std::cerr << "------------------------------------------------------------------------\n";
        std::cerr << std::left << std::setw(30) << "File Parsing:" << std::chrono::duration<double, std::milli>(t_parse - t_start).count() << "\n";
        std::cerr << std::left << std::setw(30) << "Event Processing (Del/Add):" << std::chrono::duration<double, std::milli>(t_events - t_parse).count() << "\n";
        std::cerr << std::left << std::setw(30) << "Correlated Distances (GPU):" << std::chrono::duration<double, std::milli>(t_corr - t_events).count() << "\n";
        std::cerr << std::left << std::setw(30) << "Solution Loading & Packing:" << std::chrono::duration<double, std::milli>(t_load - t_corr).count() << "\n";
        std::cerr << std::left << std::setw(30) << "runVND Execution:" << std::chrono::duration<double, std::milli>(t_vnd - t_load).count() << "\n";
        std::cerr << std::left << std::setw(30) << "Export & Write to Disk:" << std::chrono::duration<double, std::milli>(t_end - t_vnd).count() << "\n";
        std::cerr << "------------------------------------------------------------------------\n";
        std::cerr << std::left << std::setw(30) << "TOTAL PIPELINE TIME:" << std::chrono::duration<double, std::milli>(t_end - t_start).count() << "\n";
        std::cerr << "========================================================================\n\n";
    }
}

// ══════════════════════════════════════════════════════════════════════════════
//  Main Routing Entry Point
// ══════════════════════════════════════════════════════════════════════════════
static void printUsage() {
    std::cerr << "Usage:\n"
              << "  dynamic_cvrp_profiler [-v] [-t] <in.vrp> <in.sol> <out.sol> <out.vrp> <events.txt>\n"
              << "\n"
              << "  The events.txt file should contain lines like:\n"
              << "    ADD 150.5 100.2 5.0\n"
              << "    DEL 42\n";
}

int main(int argc, char* argv[]) {
    auto start_time = std::chrono::high_resolution_clock::now();
    bool verbose = false;
    bool timecheck = false;
    std::vector<std::string> args;
    
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-v") verbose = true;
        else if (arg == "-t") timecheck = true;
        else args.push_back(arg);
    }

    if (args.size() != 5) { 
        std::cerr << "ERROR: Expected exactly 5 file paths.\n\n";
        printUsage(); 
        return 1; 
    }

    try {
        BatchEngine engine;
        engine.verbose = verbose;
        engine.timecheck = timecheck;
        
        engine.run(args[0], args[1], args[2], args[3], args[4]);
    }
    catch (const std::string& e) { std::cerr << "ERROR: " << e << "\n"; return 1; }
    catch (const std::exception& e) { std::cerr << "ERROR: " << e.what() << "\n"; return 1; }

    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end_time - start_time;
    if (verbose) {
        std::cerr << "[time]  Total time: " << diff.count() << " seconds\n";
    }

    return 0;
}
