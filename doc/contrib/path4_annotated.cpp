// [VM] ===========================================================================
// [VM] path4.cpp by Zhao Hui Du -- annotated copy.
// [VM] 
// [VM] Source: https://github.com/emathgroup/selectedTopics/blob/master/content/
// [VM]         attached/files/path4.cpp
// [VM] The code below is unchanged from the copy I used (md5 753d0be46106397284bca57f9003a7b4).
// [VM] Every line of this file that starts with "// [VM]" is an annotation added
// [VM] by Victor S. Miller (2026-11).  Deleting those lines gives back the original
// [VM] file exactly.
// [VM] 
// [VM] WHAT THE PROGRAM COMPUTES
// [VM]   The number of undirected Hamiltonian paths of the square-sum graph G_N
// [VM]   (vertices 1..N, i ~ j iff i+j is a perfect square), OEIS A071983.
// [VM] 
// [VM] HOW (as I understand it)
// [VM]   * Endpoint trick: one start state per pair {i,j}, holding the "pair"
// [VM]     (i,j) as a pseudo-edge.  A Hamiltonian path from i to j is then a
// [VM]     Hamiltonian cycle that uses the pseudo-edge, so the program really
// [VM]     counts cycles, and every vertex of the final structure has degree 2.
// [VM]   * Vertices are processed in descending order x = N, N-1, ..., 1.  When x
// [VM]     is processed it takes its remaining edges to smaller neighbours c < x.
// [VM]   * A state (struct IS) records, for the vertices below x:
// [VM]       pairs[] : the two ends of every path fragment (canonically sorted);
// [VM]       mask    : vertices already of degree 2 (interior), not yet processed;
// [VM]       other vertices below x have degree 0.
// [VM]   * Levels N..N-D are a dynamic program (equal states are merged in a
// [VM]     std::map); below that, search() enumerates by depth-first search.
// [VM] 
// [VM] WHERE THE PRUNING IS -- the part I would most like to ask about.
// [VM]   Every new state is accepted only if all three of these pass:
// [VM]     (P1) makenewis(...)             legal move; premature cycle closure
// [VM]                                     rejected (see makenewis, "merge them").
// [VM]     (P2) nis.cnpair + nis.mbc(x) < x a counting bound (see update_for_x).
// [VM]     (P3) nis.is_connected(x)        the main pruning test, three parts:
// [VM]            (a) degree test: a vertex of the remaining graph with degree 1
// [VM]                cannot lie on a Hamiltonian cycle;
// [VM]            (b) connectivity test: the remaining graph must be connected;
// [VM]            (c) forced edges: an end with only one possible edge must take
// [VM]                it; the edge is added and the tests are re-applied.
// [VM]   In our own program (frontier DP, any vertex order) we use the analogues
// [VM]   of (a) and (b): we discard a state when its remaining graph is
// [VM]   disconnected, or when it forces more than two path ends.  I credit the
// [VM]   idea to this program.  We do not use (c).
// [VM] ===========================================================================
#include <stdio.h>
#include <string.h>
#include <omp.h>
#include <iostream>
#include <map>
#include <vector>
#ifndef N
#define N 50
#endif

// [VM] STATE.  For the vertices below the current vertex x:
// [VM]   pairs[2k], pairs[2k+1] : the two ends of fragment k (smaller first,
// [VM]                            fragments sorted by their smaller end), so
// [VM]                            the representation is canonical and equal
// [VM]                            states compare equal in the std::map;
// [VM]   mask                   : bit i set  <=>  vertex i < x already has
// [VM]                            degree 2;
// [VM]   all other vertices below x have degree 0 so far.
struct IS{
    char cnpair;//count of pairs
    char pairs[N];//list of pairs and single
    long mask;
// [VM] mbc(x) = number of masked (degree-2) vertices below x.
    int  mbc(int x)const{
	int i,c=0;
	for(i=1;i<x;i++){
		if(mask&(1L<<i))c++;
	}
	return c;
    }
    bool is_connected(int x);
    bool merge_two_pairs(int a, int b);
    bool add_new_pair(int v1, int v2);
    bool change_pair_new_value(int pid, int v);
    void output()const{
	int i;
	for(i=0;i<cnpair;i++){
	    std::cout<<"{"<<(int)pairs[2*i]<<","<<(int)pairs[2*i+1]<<"}";
	}
	if(mask!=0){
	    std::cout<<"M< ";
	    int i;
	    for(i=0;i<64;i++){
		if(mask&(1L<<i)){
		    std::cout<<i<<" ";
		}
	    }
	    std::cout<<">";
	}
	std::cout<<std::endl;
    }
    int get_x_index(int x)const{
	int i;
	for(i=0;i<2*cnpair;i++){
	    if(pairs[i]==x)return i;
	}
	return -1;
    }
    bool operator<(const struct IS& is)const{
	if(mask<is.mask)return true;
	if(mask>is.mask)return false;
	if(cnpair<is.cnpair)return true;
	if(cnpair>is.cnpair)return false;
	int i;
	for(i=0;i<2*cnpair;i++){
	    if(pairs[i]<is.pairs[i])return true;
	    if(pairs[i]>is.pairs[i])return false;
	}
	return false;
    }
    bool operator==(const struct IS& is)const{
	if(mask!=is.mask)return false;
	if(cnpair!=is.cnpair)return false;
	int i;
	for(i=0;i<2*cnpair;i++){
	    if(pairs[i]!=is.pairs[i])return false;
	}
	return true;
    }
};

int sqrlist[N];
int sqrc;
typedef std::map<IS, long> ISMAP;
ISMAP is1, is2, *isp, *isn;

// [VM] update_map / update_map_to / merge_map: a small union-find on vertex
// [VM] numbers, used by is_connected() to find connected components.
int update_map(char map[N], int j)
{
    if(map[j]==j)return j;
    if(j<=0||j>=N){
	    printf("Invalid found\n");
    }
    map[j]=update_map(map, map[j]);
    if(map[j]<=0){
	    printf("Invalid found in update_map\n");
    }
    return map[j];
}

void update_map_to(char map[N], int k, int kv)
{
    int n=map[k];
    map[k]=kv;
    if(n!=k&&n!=kv){
	update_map_to(map,n,kv);
    }
}

void merge_map(char map[N], int k, int j)
{
    int mj = update_map(map, j);
    if(mj<=0){
	    printf("Invalid value\n");
    }
    if(map[k]!=mj){
	update_map_to(map, k, mj);
    }
}
bool makenewis(IS& nis, const IS& ois, int c1, int c2, int step);

// [VM] =====================  PRUNING TEST (P3)  =========================
// [VM] Called on every new state after vertex x has been processed.
// [VM] "Remaining graph" R: the vertices i < x that are NOT masked (degree 0
// [VM] or fragment ends), with
// [VM]   - one edge per fragment, joining its two ends (the fragment itself),
// [VM]   - every edge of G between two such vertices, except the edge
// [VM]     joining the two ends of one fragment (taking it would close a
// [VM]     cycle too early; see "useless edge" below).
// [VM] Every Hamiltonian cycle extending the state restricts to a spanning
// [VM] cycle of R, so R must be connected and have minimum degree >= 2.
bool IS::is_connected(int x)
{
    char map[N+1];
    char deg[N+1];
    char pedge[N+1];
    int i,j;
    int nc=0;
    for(i=1;i<x;i++){
	pedge[i]=-1;
	deg[i]=0;
	if(mask&(1L<<i)){
	    map[i]=-1;
	}else{
	    map[i]=i;
	}
    }
// [VM] Each fragment contributes one edge between its two ends (deg++ on both)
// [VM] and puts both ends in the same union-find class.
    for(i=0;i<cnpair;i++){
	deg[pairs[2*i+1]]++;deg[pairs[2*i]]++;
	map[pairs[2*i+1]]=pairs[2*i];
	pedge[pairs[2*i]]=pairs[2*i+1];
	pedge[pairs[2*i+1]]=pairs[2*i];
    }
// [VM] Add the available edges i -- k (k = s - i for a square s, i < k < x,
// [VM] both unmasked).  nc counts the vertices of R.
    for(i=1;i<x;i++){
	if((mask&(1L<<i))==0){
	    nc++;
	    for(j=0;j<sqrc;j++){
		if(sqrlist[j]<=2*i)continue;
		if(sqrlist[j]-i>=x)break;
		int k=sqrlist[j]-i;
		if(mask&(1L<<k))continue;
		//map k to j
// [VM] Skip the edge joining the two ends of one fragment.
		if(pedge[k]==i)continue;//useless edge
		merge_map(map, k,i);
		deg[k]++;deg[i]++;
	    }
	}
    }
    int ov=-1;
    int onec=0;
// [VM] ---- (P3a) DEGREE TEST and (P3b) CONNECTIVITY TEST ----
    for(i=1;i<x;i++){
	if((mask&(1L<<i))==0){
// [VM] (The degree-0 test is commented out; the connectivity test below
// [VM] covers it when nc > 1.)
//	    if(deg[i]==0&&nc>1)return false;
// [VM] (P3a) A vertex of degree 1 in R cannot lie on a spanning cycle of R:
// [VM] prune.  (Exception nc <= 2: the last fragment may close directly.)
	    if(deg[i]==1&&nc>2){
	        return false;
	    }
	    int nv=update_map(map, i);
// [VM] (P3b) All vertices of R must be in one union-find class.
	    if(ov==-1){
		ov=nv;
	    }else if(ov!=nv){//not connected graph
		    return false;
	    }
	}
    }
// [VM] ---- (P3c) FORCED EDGE ----
// [VM] Find a fragment end pairs[i] whose degree in R is exactly 2: its own
// [VM] fragment edge plus exactly one available edge.  In any Hamiltonian
// [VM] cycle that end must use that edge, so the edge is committed now.
#if 1
    for(i=0;i<2*cnpair;i++){
	if(deg[pairs[i]]==2){//collapse on the node
	    break;
	}
    }
    if(i<2*cnpair){
// [VM] Look for the (unique) available neighbour k of pairs[i]: not itself,
// [VM] not its own partner, not masked.
            for(j=0;j<sqrc;j++){
                if(sqrlist[j]<=pairs[i])continue;
                if(sqrlist[j]- pairs[i]>=x)break;
                int k=sqrlist[j]- pairs[i];
		if(k==pairs[i])continue;
		if(k==pairs[i^1])continue;
                if(mask&(1L<<k))continue;
                //map k to pairs[i] found
		{
		    IS nis;
#ifdef DEBUG
		    printf("Connect %d to %d\n",pairs[i],k);
#endif
// [VM] Commit the forced edge pairs[i] -- k, then re-apply (P1), (P2) and the
// [VM] whole of (P3) to the result, recursively.  If the result survives,
// [VM] this state is replaced by it (so states that differ only by forced
// [VM] edges merge in the map); otherwise the state is pruned.
		    if(makenewis(nis, *this,pairs[i], k, x)&&nis.cnpair+nis.mbc(x)<x&&nis.is_connected(x)){
#ifdef DEBUG
			    printf("Simp to\n");
			    nis.output();
#endif
			*this = nis;
		    }else{
#ifdef DEBUG
			    printf("Filter\n");
			    nis.output();
#endif
			return false;
		    }
		    break;
		}
            }

    }
#endif
// [VM] All tests passed: the state may still extend to a Hamiltonian cycle.
    return true;
}

void init_sqrs()
{
    int i;
    for(i=2;i*i<2*N;i++){
	sqrlist[sqrc++]=i*i;
    }
}

// [VM] ENDPOINT TRICK: one start state per pair 1 <= i < j <= N, weight 1,
// [VM] holding the single "fragment" (i,j) -- a pseudo-edge joining the two
// [VM] ends of the Hamiltonian path.  (The vector cands is not used.)
void init_for_N()
{
    std::vector<int> cands;
    int i,j;
    for(i=0;i<sqrc;i++){
	if(sqrlist[i]<=N)continue;
	int c=sqrlist[i]-N;
	if(c<N&&c>0){
	    cands.push_back(c);
	}
    }
    for(i=1;i<=N;i++)for(j=i+1;j<=N;j++){
	 IS is;
	 is.cnpair=1;
	 is.pairs[0]=i;//create pseudo edge link cands[i] & cands[j]
	 is.pairs[1]=j;
	 is.mask=0L;
	 is1.insert(std::make_pair(is,1L));
    }
    isn=&is1;
    isp=&is2;
}

bool IS::add_new_pair(int v1, int v2)
{
    if(v2<v1)return add_new_pair(v2,v1);
    char bkpairs[N];
    memcpy(bkpairs,pairs,N);
    int i,j=0;
    for(i=0;i<cnpair;i++){
	if(v1<bkpairs[i*2]&&(i==0||v1>=bkpairs[2*i-2])){
	    pairs[2*j]=v1;pairs[2*j+1]=v2;j++;
	}
	pairs[2*j]=bkpairs[2*i];pairs[2*j+1]=bkpairs[2*i+1];j++;
    }
    if(cnpair==0||v1>=bkpairs[2*cnpair-2]){//add at the end
	pairs[2*cnpair]=v1;pairs[2*cnpair+1]=v2;j++;
    }
    cnpair++;
    return true;
}

bool IS::merge_two_pairs(int a, int b)
{
    int index1 = a;
    int index2 = b;
    if(index1<0||index1>=2*cnpair)return false;
    if(index2<0||index2>=2*cnpair)return false;
    if(index1/2==index2/2){
	return false;
    }
    int newx1 = pairs[index1^1], newx2=pairs[index2^1];
    if(newx1>newx2){
	int tmp=newx1;newx1=newx2;newx2=tmp;
    }
    mask |= (1L<<pairs[a])|(1L<<pairs[b]);
    int i,j=0;
    char bkpairs[N];
    memcpy(bkpairs,pairs,N);
    for(i=0;i<cnpair;i++){
	if(newx1<=bkpairs[2*i]&&(i==0||newx1>bkpairs[2*i-2])){//found location to insert new item
	    pairs[2*j]=newx1;pairs[2*j+1]=newx2;j++;
	}
	if(i==index1/2||i==index2/2)continue;
	pairs[2*j]=bkpairs[2*i];pairs[2*j+1]=bkpairs[2*i+1];j++;
    }
    if(newx1>bkpairs[2*cnpair-2]){
	pairs[2*cnpair-4]=newx1;pairs[2*cnpair-3]=newx2;j++;
    }
    cnpair--;
    return true;
}

bool IS::change_pair_new_value(int pid, int v)
{
    int newx1 = pairs[pid^1];
    int newx2 = v;
    if(newx1>newx2){
	int tmp=newx1;newx1=newx2;newx2=tmp;
    }
    char oldpair[N];
    memcpy(oldpair,pairs,N);
    mask |= 1L<<pairs[pid];
    int i,j=0;
    for(i=0;i<cnpair;i++){
        if(newx1<=oldpair[2*i]&&(i==0||newx1>oldpair[2*i-2])){//found location to insert new item
            pairs[2*j]=newx1;pairs[2*j+1]=newx2;j++;
        }
	if(i==pid/2)continue;
	pairs[2*j]=oldpair[2*i];pairs[2*j+1]=oldpair[2*i+1];j++;
    }
    if(newx1>oldpair[2*cnpair-2]){
        pairs[2*cnpair-2]=newx1;pairs[2*cnpair-1]=newx2;j++;
    }//do not change single and count of pairs
    return true;
}

// [VM] ===================  TRANSITION and (P1)  =========================
// [VM] makenewis(nis, ois, c1, c2, step): add the edge c1 -- c2 (in practice
// [VM] the two new edges at x, written as one fragment piece) to state ois.
// [VM]   both are ends of fragments  -> join the two fragments, or, if they
// [VM]                                  are the two ends of ONE fragment,
// [VM]                                  close the cycle (allowed only at the end);
// [VM]   one is an end               -> extend that fragment;
// [VM]   neither                     -> create a new fragment.
bool makenewis(IS& nis, const IS& ois, int c1, int c2, int step)//connect c1 & c2 into one group
{
    int index1 = ois.get_x_index(c1);
    int index2 = ois.get_x_index(c2);
    nis = ois;
    if(index1>=0&&index2>=0){
	//check for end status
// [VM] (P1) Closing the cycle: allowed only if this is the only fragment and
// [VM] every vertex 1..step-1 is already of degree 2 (val = bits 1..step-1).
// [VM] Otherwise the state is rejected (a premature cycle).
	if((index1^1)==index2){//merge them together
	    if(ois.cnpair!=1)return false;
	    long val=(1L<<step)-2;
	    if(((ois.mask|(1L<<c1)|(1L<<c2))&val)!=val)return false;
	    nis.mask = val;
	    nis.cnpair=0;
	    return true;
	}
        return nis.merge_two_pairs(index1, index2);
    }else if(index1>=0&&index2<0){
        return nis.change_pair_new_value(index1,c2);
    }else if(index1<0&&index2>=0){
	return nis.change_pair_new_value(index2, c1);
    }else{//both minus
	return nis.add_new_pair(c1,c2);
    }
}

// [VM] ===================  ONE DP LEVEL (vertex x)  =====================
// [VM] cands = neighbours c of x with c < x.  For every state:
void update_for_x(int x)
{
    std::vector<int> cands;
    int i,j;
    for(i=0;i<sqrc;i++){
        if(sqrlist[i]<=x)continue;
        int c=sqrlist[i]-x;
        if(c<x&&c>0){
            cands.push_back(c);
        }else if(c>=x)break;
    }
#ifdef DEBUG
    std::cout<<"Update for level "<<x<<std::endl;
#endif
    ISMAP::iterator mit;
    isp->clear();
    for(mit = isn->begin(); mit!=isn->end();++mit){
// [VM] x already has degree 2: nothing to do, x leaves the state.
// [VM] (P2) is re-checked because x has left the count.
	if(mit->first.mask &(1L<<x)){//The number has been masked, copy it to next level and do nothing
	    IS nis=mit->first; nis.mask&=~(1L<<x);//remove x from mask, it is not required any more
// [VM] (P2) COUNTING TEST: cnpair + mbc(x) < x.
// [VM] There are x-1 vertices below x; each fragment has two ends among them
// [VM] and each masked vertex is one of them.  (A sharper sound form would
// [VM] be 2*cnpair + mbc(x) <= x-1.)
	    if(nis.cnpair+nis.mbc(x)<x){
#ifdef DEBUG
		std::cout<<"Copy from upper Level:"<<std::endl;
		nis.output();
#endif
	        (*isp)[nis]+=mit->second;
	    }
	    continue;
	}
	int xindex = mit->first.get_x_index(x);
// [VM] x has degree 0: it must take TWO edges to smaller neighbours.
	if(xindex<0){//number x has never been used
	    for(i=0;i<cands.size();i++){//try to connect it to two cands
		if(mit->first.mask&(1L<<cands[i]))continue;//The number has been fully consumed
		for(j=i+1;j<cands.size();j++){
		    if(mit->first.mask&(1L<<cands[j]))continue;
		    IS nis;
// [VM] Accept the new state only if (P1), (P2) and (P3) all pass.
		    if(makenewis(nis, mit->first, cands[i],cands[j],x)&&nis.cnpair+nis.mbc(x)<x&&nis.is_connected(x)){
#ifdef DEBUG
			std::cout<<"From "<<std::endl;
			mit->first.output();
			std::cout<<"Add "<<cands[i]<<"=>"<<cands[j]<<std::endl;
			nis.output();
#endif
		        (*isp)[nis]+=mit->second;
		    }
		}
	    }
// [VM] x is a fragment end (degree 1): it must take ONE more edge.
	}else{//number x has been connected to one group, try to connect it to another cands
	    for(i=0;i<cands.size();i++){
		if(mit->first.mask&(1L<<cands[i]))continue;
		IS nis;
// [VM] Accept only if (P1), (P2) and (P3) pass; x then leaves the state.
		if(makenewis(nis, mit->first, cands[i],x, x)&&nis.cnpair+nis.mbc(x)<x&&nis.is_connected(x)){
		    nis.mask&=~(1L<<x);
#ifdef DEBUG
		    std::cout<<"From "<<std::endl;
		    mit->first.output();
		    std::cout<<"Add "<<cands[i]<<"=>"<<x<<std::endl;
		    nis.output();
#endif
		    (*isp)[nis]+=mit->second;
		}
	    }
	}
    }
// [VM] Equal states have been merged by (*isp)[nis] += count.
    ISMAP *tmp = isp;isp=isn;isn=tmp;//swap isp and isn;
}

long tcount;

// [VM] ===================  DEPTH-FIRST PART  ============================
// [VM] Same transitions and the same pruning (P1)-(P3) as update_for_x, but
// [VM] states are not merged: each surviving state of the DP stage is
// [VM] expanded by backtracking, with its count as weight.
void search(const IS& is, long weight, int x)
{
    while(x>=1&&is.mask&(1L<<x)){x--;}
// [VM] All vertices processed: a Hamiltonian cycle (with the pseudo-edge),
// [VM] i.e. a Hamiltonian path, has been completed.
    if(x<=0){//end of search, a result found
	 if(is.cnpair==0){
#pragma omp atomic update
		 tcount+=weight;
	 }
	 return;
    }
    std::vector<int> cands;
    int i,j;
    for(i=0;i<sqrc;i++){
        if(sqrlist[i]<=x)continue;
        int c=sqrlist[i]-x;
        if(c<x&&c>0){
            cands.push_back(c);
        }else if(c>=x)break;
    }
    int xindex = is.get_x_index(x);
        if(xindex<0){//number x has never been used
            for(i=0;i<cands.size();i++){//try to connect it to two cands
                if(is.mask&(1L<<cands[i]))continue;//The number has been fully consumed
                for(j=i+1;j<cands.size();j++){
                    if(is.mask&(1L<<cands[j]))continue;
                    IS nis;
                    if(makenewis(nis, is, cands[i],cands[j],x)&&nis.cnpair+nis.mbc(x)<x&&nis.is_connected(x)){
			search(nis, weight, x-1);
                    }
                }
            }
        }else{//number x has been connected to one group, try to connect it to another cands
            for(i=0;i<cands.size();i++){
                if(is.mask&(1L<<cands[i]))continue;
                IS nis;
                if(makenewis(nis, is, cands[i],x, x)&&nis.cnpair+nis.mbc(x)<x&&nis.is_connected(x)){
                    nis.mask&=~(1L<<x);
		    search(nis, weight, x-1);
                }
            }
        }
}

// [VM] D: number of DP levels (N .. N-D) before switching to search().
#define D 6
int main()
{
    int i;
    init_sqrs();
    init_for_N();
    for(i=N;i>=N-D&&i>=1;i--){
	update_for_x(i);
    }

    size_t tsize = (*isn).size();
    printf("search size %lu\n",tsize);fflush(stdout);
    ISMAP::iterator it = (*isn).begin();
// [VM] The states left after the DP stage are distributed over OpenMP threads.
#pragma omp parallel
    {
	while(1){
	    ISMAP::iterator cit;
	    bool isend=false;
#pragma omp critical
	    {
		 if(it==(*isn).end()){
		    isend=true;
		 }else{
		    cit = it++;
		 }
	    }
	    if(isend)break;
	    search(cit->first,cit->second, N-D-1);
	}
    }

    printf("%ld\n",tcount);
    return 0;
}
