// Exact dyadic Taylor verification for three and four sources. Compile twice, with -DDIM=3 and -DDIM=4.
// C++17, GMP, OpenMP, 64-bit long. No floating point is used for decisions. Started by dimensions.py.
#include <array>
#include <algorithm>
#include <vector>
#include <cassert>
#include <iostream>
#include <fstream>
#include <gmpxx.h>
#include <omp.h>
using namespace std;
#ifdef NDEBUG
#error Assertions must be enabled
#endif
constexpr int d=DIM;
#ifndef ORDER
#define ORDER 8
#endif
constexpr int K=ORDER;
using ll=long;
using I=__int128_t;
constexpr ll U=10000000000000000L;
constexpr ll limit=100*U;
static_assert(sizeof(ll)==8);
typedef array<int,d> Key;
int N,degree;
mpz_class den;
vector<Key> keys;
vector<int> ind;
int code(Key a){
 int r=0;for(int x:a)r=r*(N+1)+x;return r;
}
int loc(Key a){int v=ind.at(code(a));assert(v>=0);return v;}
int sumdeg(Key a){int n=0;for(auto x:a)n+=x;return n;}
void enumerate(Key a,int i,int left){
 if(i==d){if(!left){ind[code(a)]=keys.size();keys.push_back(a);}return;}
 for(int j=0;j<=min(left,N);j++){a[i]=j;enumerate(a,i+1,left-j);}
}
using Big=vector<mpz_class>;
array<vector<vector<int>>,d> lines;
struct Prod{int i,j,k;};
vector<Prod> P,avgprod;
int B;
Big read_poly(){
 int dim;cin>>dim>>N>>degree>>den;assert(dim==d);assert(den>0 && N>=K+3 && N<=40 && degree<=60);
 int m=1;for(int i=0;i<d;i++)m*=N+1;
 ind.resize(m,-1);
 for(int j=0;j<=degree;j++){enumerate({},0,j);if(j==K)B=keys.size();}
 Big c(keys.size());
 Key a;
 while(cin>>a[0]){
    for(int i=1;i<d;i++)cin>>a[i];
    mpz_class v;cin>>v;assert(cin && is_sorted(a.begin(),a.end()));
    do{assert(!c[loc(a)]);c[loc(a)]=v;}while(next_permutation(a.begin(),a.end()));
 }
 if(d==4)assert(c[0]*U==den*(-17212699673392100L));
 for(int i=0;i<(int)c.size();i++)for(int k=0;k<d;k++)if(!keys[i][k]){
    auto j=keys[i];vector<int> line;
    int maxj=min(N,degree-sumdeg(j));
    for(int w=0;w<=maxj;w++){j[k]=w;line.push_back(loc(j));}
    mpz_class end=0;for(int v=1;v<=maxj;v++)end+=v*c[line[v]];
    assert(end==(i==0?mpz_class(2*den):mpz_class(0)));
    if(maxj)assert(c[line[1]]==(i==0?den:mpz_class(0)));
    lines[k].push_back(line);
 }
 for(int i=0;i<B;i++)for(int j=0;j<B;j++){
    Key a;int D=1;
    for(int k=0;k<d;k++){a[k]=keys[i][k]+keys[j][k];if(a[k]%2)D=0;else D*=a[k]+1;}
    if(sumdeg(a)<=K)P.push_back({i,j,loc(a)});
    if(D)avgprod.push_back({i,j,D});
 }
 return c;
}
// Substitute (a+x)/2^h in one axis. Keep a common denominator 2^(h*N).
void change(Big &r,const Big &src,int k,int a,int h){
 for(auto &line:lines[k]){
    int last=(int)line.size()-1;
    for(int i=0;i<=last;i++)r[line[i]]=src[line[i]]<<(h*(N-i));
    for(int pass=1;pass<=last;pass++)
      for(int i=last-1;i>=pass-1;i--)
        mpz_addmul_ui(r[line[i]].get_mpz_t(),r[line[i+1]].get_mpz_t(),a);
 }
}
struct Split{int tag;};
void need(bool x,int tag=0){if(!x)throw Split{tag};}
ll small(I x){need(-limit<x && x<limit,1);return (ll)x;}
ll ceilq(I n,I m){assert(n>=0 && m>0);return small((n+m-1)/m);}
ll mag(ll x){assert(x>-limit && x<limit);return x>=0?x:-x;}
struct TM{
 vector<ll> c;
 ll e;
 TM(ll a=0,ll r=0):c(B),e(r){c[0]=small(a);}
 ll non()const{I v=e;for(int i=1;i<B;i++)v+=mag(c[i]);return small(v);}
 ll norm()const{return small((I)mag(c[0])+non());}
 ll lo()const{return c[0]-non();}
 ll hi()const{return c[0]+non();}
};
TM plusT(const TM&a,const TM&b){
 TM x;for(int i=0;i<B;i++)x.c[i]=small((I)a.c[i]+b.c[i]);
 x.e=small((I)a.e+b.e);return x;
}
TM scale(const TM&a,ll m,ll n=1){
 assert(n>0);TM x;for(int i=0;i<B;i++)x.c[i]=small((I)a.c[i]*m/n);
 x.e=small((I)ceilq((I)a.e*mag(m),n)+(n==1?0:B));return x;
}
TM operator+(const TM&a,const TM&b){return plusT(a,b);}
TM operator-(const TM&a,const TM&b){return plusT(a,scale(b,-1));}
TM operator*(const TM&a,const TM&b){
 I omit=(I)a.norm()*b.norm();
 vector<I> t(B);
 for(auto p:P){
    I x=(I)a.c[p.i]*b.c[p.j];
    t[p.k]+=x;omit-=x<0?-x:x;
 }
 TM r;for(int i=0;i<B;i++)r.c[i]=small(t[i]/U);
 r.e=small((I)ceilq(omit,U)+B);return r;
}
TM series(TM x,int kind){
 ll b=x.norm();need(b<U,2);
 TM y(U);
 for(int i=K;i>0;i--){
    if(kind)y=TM(U)+scale(x*y,kind-2*(i-1),2*i);
    else y=TM(U)+scale(x*y,1,i);
 }
 ll tail=U;
 for(int j=0;j<K+1;j++)tail=ceilq((I)tail*b,U);
 y.e=small((I)y.e+ceilq((I)tail*U,U-b));return y;
}
TM rel(TM x){ll a=x.c[0];need(a>0,3);x.c[0]=0;return scale(x,U,a);}
TM exneg(TM x){
 ll a=-x.c[0];need(mag(a)<=5*U,4);
 x.c[0]=0;
 ll s=U;for(int i=70;i>=1;i--)s=small(U+(I)a*s/(i*U));
 return TM(s,160)*series(scale(x,-1),0);
}
TM ratio(TM t,TM p){
 need(p.c[0]>0 && t.c[0]>0,5);
 mpz_class b=mpz_class(t.c[0])*U*U/p.c[0];b=sqrt(b);
 assert(b.fits_slong_p());
 return TM(b.get_si(),1)*(series(rel(t),1)*series(rel(p),-1));
}
struct Jets{
 const Big &c;mpz_class denom; int m;
 TM operator()(int u=-1,int v=-1)const{
    int diff=(u>=0)+(v>=0);
    TM r;
    mpz_class tail=0,tmp;
    for(int i=0;i<(int)keys.size();i++){
        if(c[i]==0)continue;
        Key a=keys[i];
        ll f=1;
        if(u>=0)f*=a[u]--;
        if(v>=0)f*=a[v]--;
        if(!f)continue;
        if(sumdeg(a)>K){
           if(c[i]>0)mpz_addmul_ui(tail.get_mpz_t(),c[i].get_mpz_t(),f);
           else mpz_submul_ui(tail.get_mpz_t(),c[i].get_mpz_t(),f);
        }else{
           tmp=c[i]*f*U;
           for(int j=0;j<diff;j++)tmp*=m;
           tmp/=denom;need(tmp.fits_slong_p(),6);
           r.c[loc(a)]=small(tmp.get_si());
        }
    }
    tail*=U;for(int j=0;j<diff;j++)tail*=m;
    tail/=denom;need(tail.fits_slong_p(),7);
    r.e=small((I)tail.get_si()+1+B);
    return r;
 }
 void thirds()const{
    mpz_class tail=0;
    for(int i=0;i<(int)keys.size();i++){
        auto a=keys[i];int j=sumdeg(a);if(j<3)continue;
        int f=j*(j-1)*(j-2);
        if(c[i]>0)mpz_addmul_ui(tail.get_mpz_t(),c[i].get_mpz_t(),f);
        else mpz_submul_ui(tail.get_mpz_t(),c[i].get_mpz_t(),f);
    }
    need(tail*m*m*m<=100000*denom,8);
 }
};
ll rad(I n){ // upper integer square root when n < limit^2
 assert(n>=0 && n<(I)limit*limit);
 ll a=0,b=limit;
 while(b-a>1){ll c=(a+b)/2;if((I)c*c<n)a=c;else b=c;}
 return b;
}
struct Stats{ll sup,rms,mean,center,error;};
Stats check(const Big&c,const mpz_class&denom,int m,Key centers){
 Jets jet{c,denom,m};TM z=jet();TM A((2-d)*U/2);TM cash=scale(z,-1)-TM(U/2); TM score(136*(U/100));
 if(d==3){
    need(z.lo()>=-135*(U/100) && z.hi()<=230*(U/100),9);
    jet.thirds();
 }
 array<TM,d> w;
 if(d==4)for(int i=0;i<d;i++){
    w[i]=TM(26*(U/1000));
    for(int k=0;k<d;k++){
       TM u((ll)((I)U*centers[k]/m),2); Key e{};e[k]=1;u.c[loc(e)]=U/m;
       w[i]=w[i]-scale(u,(k==i?100:3),100);
    }
 }
 for(int i=0;i<d;i++){
    TM t(U+(ll)((I)U*centers[i]/m),2);
    Key dir{};dir[i]=1;t.c[loc(dir)]=U/m;
    TM p=jet(i),j=jet(i,i);need(p.lo()>0,10);
    TM r=ratio(t,p);
    A=A+scale(r*(TM(3*U)-r*r*j),1,4);
    if(d==4){
        need(p.lo()>=7*(U/10) && (p-scale(t,101,100)).hi()<=0,19);
        ll off=0;for(int k=0;k<4;k++)if(k!=i)off=small((I)off+jet(i,k).norm());
        TM L=t*j+scale(p,3)-t*TM(off);
        TM v=w[i];
        for(int k=0;k<4;k++)if(k!=i && w[k].hi()>0){
           TM u=w[k].lo()>=0?w[k]:TM(w[k].hi()/2,(w[k].hi()+1)/2);
           L=L-scale(u*(scale(t,206,100)+scale(u,3)),54,100);
        }
        need(L.lo()>=0 || (L+scale(v*(scale(t,182,100)-scale(v,3)),18)).lo()>=0,20);
        TM invt=series(rel(t),-1); // use squared inverse square root
        ll t0=t.c[0];
        TM inv0(small((I)U*U/t0),1);
        score=score-scale(r,3,2)+scale(r*r*r*invt*invt*inv0,9,400);
        TM slope=scale(r*(t*j+scale(p,3)-t*TM(off)),1,2);
        TM s=t-TM(U);
        cash=cash+t*p*(r-TM(U/2));
        need((slope-scale(s,12)+TM(34*(U/100))).lo()>=0 ||
             (slope-scale(s,5)-TM(3*(U/100))).lo()>=0 ||
              slope.lo()>=12*(U/10),21);
    }
    if(d==3){
        need(p.lo()>=80*(U/100) && (p-scale(t,61,100)).lo()>=0 &&
             (p-scale(t,101,100)).hi()<=0,11);
        need(j.norm()<=46*(U/10),12);
        ll off=0;for(int k=0;k<d;k++)if(k!=i)off=small((I)off+jet(i,k).norm());
        need(off<=65*(U/100),13);
        need((t*j+scale(p,3)-scale(t,29,100)).lo()>=off*2 ||
             (t*j+scale(p,3)-scale(t,29,100)-t*TM(off)).lo()>=0,14);
        // slope derivative b for p within .01 of the polynomial slope
        TM y=p;y.e+=U/100;
        TM ry=ratio(t,y);
        TM b=scale(ry*ry*ry*(t*j-y),3,8);
        need(b.norm()*1LL<=scale(y*t,165,100).lo(),15);
    }
 }
 if(d==4){
    TM w=exneg(z-TM(-17212699673392100L));
    need((A-scale(w,501,100)).lo()>0,16);
    TM E=exneg(z);
    need(E.lo()>4*(U/100) && E.hi()<6*U,22);
    TM R=A-E;
    need(R.norm()<=U/50 && R.e<=U/20000 && R.norm()*10<=E.lo(),23);
    I sum=0;
    for(auto p:avgprod)sum+=(I)R.c[p.i]*R.c[p.j]/p.k+1;
    ll rs=small((I)rad(sum)+R.e);
    // integral of R^2/exp(-z) and bound on R^2
    TM Z=cash+R;
    I avg=0;ll err=Z.e;
    for(auto p:avgprod)if(!p.i){avg+=Z.c[p.j]/p.k;err++;}
    score=score+scale(A,1011,1000);
    ll positive=0;
    if(score.hi()>0){
        I sum2=0,first=0;
        for(auto p:avgprod){
            sum2+=(I)score.c[p.i]*score.c[p.j]/p.k+1;
            if(!p.i)first+=score.c[p.j]/p.k+1;
        }
        ll posbound=small((first+rad(sum2)+1)/2+score.e);
        positive=min(score.hi(),posbound);
        if(score.lo()>0)positive=min(positive,small(first+score.e));
        assert(positive>=0);
        need(m>=128 || score.lo()>=0,24);
    }
    return {R.norm(),ceilq((I)rs*U,rad((I)E.lo()*U)-1),positive,small(avg),err};
 }
 TM R=A-exneg(z);
 ll M=R.norm();need(M<=5*(U/100000),17);
 I s=0,q=0;ll m0=0;
 for(auto p:avgprod){
    I x=(I)R.c[p.i]*R.c[p.j];
    s+=x/p.k+1;
    if(p.i==0){q+=R.c[p.j]/p.k;m0++;}
 }
 ll mean=small((q<0?-q:q)+m0+R.e);
 ll rms=small((I)rad(s)+R.e);
 need(R.e<=U/10000000,18);
 return {M,rms,mean,small(q),m0+R.e};
}
int main(int argc,char**argv){
 assert(argc==3);Big C=read_poly();
 int start=stoi(argv[1]),stop=stoi(argv[2]);assert(start>=1 && stop<=12);
 vector<Key> todo(1);
 vector<mpz_class> agg(6);
 for(int h=1;h<=stop;h++){
    int m=1<<h;
    vector<Key> tasks;
    for(auto a:todo){
        for(int s=0;s<(1<<d);s++){
            auto x=a;for(int i=0;i<d;i++)x[i]=2*a[i]+((s>>i)&1?1:-1);
            if(is_sorted(x.begin(),x.end()) && x[0]>0 && x[d-1]<m)tasks.push_back(x);
        }
    }
    todo.clear();if(h<start){todo.swap(tasks);continue;}
    sort(tasks.begin(),tasks.end());
    mpz_class D=den<<(N*d*h);int taken=0;
    int errors[30]={};
    #pragma omp parallel
    {
        array<Big,d> buf;
        Key prev{};for(auto &b:buf)b.resize(C.size());
        #pragma omp for schedule(dynamic,16)
        for(size_t k=0;k<tasks.size();k++){
            auto a=tasks[k];bool dirty=false;
            for(int i=0;i<d;i++)if((dirty=dirty||prev[i]!=a[i]))
               change(buf[i],i?buf[i-1]:C,i,a[i],h);
            prev=a;
            try{
                Stats s=check(buf[d-1],D,m,a);
                int mult=1;for(int i=1;i<=d;i++)mult*=i;
                for(int i=0;i<d;){int j=i;while(j<d && a[j]==a[i]){j++;mult/=j-i;}i=j;}
                mpz_class mass=mpz_class(mult)<<((stop-h)*d);
                #pragma omp critical
                {
                 taken++;agg[0]+=mass;
                 if(s.sup>agg[1])agg[1]=s.sup;
                 agg[2]+=mass*s.rms*s.rms;agg[3]+=mass*s.mean;agg[4]+=mass*s.center;agg[5]+=mass*s.error;
                }
            }catch(Split t){
                #pragma omp critical
                {
                 errors[t.tag]++;todo.push_back(a);
                }
            }
        }
    }
    cout<<"m "<<m<<" accepted "<<taken<<" split "<<todo.size()<<" tags";
    for(int i=0;i<30;i++)if(errors[i])cout<<" "<<i<<"="<<errors[i];
    cout<<endl;
    if(todo.empty())break;
 }
 mpz_class total=mpz_class(1)<<((stop-1)*d);
 cout<<"mass "<<agg[0]<<" of "<<total<<" sup scaled "<<agg[1]<<" RMS scaled "<<sqrt(mpz_class(agg[2]/total))+1<<(d==4?" positive part scaled ":" abs cell means scaled ")<<agg[3]/total+1<<endl;
 if(!todo.empty()){for(int i=0;i<min(5,(int)todo.size());i++){for(int a:todo[i])cout<<a<<" ";cout<<endl;}return 1;}
 assert(agg[0]==total);
 if(d==3){
  cout<<"abs mean scaled "<<(abs(agg[4])+agg[5])/total+1<<endl;
  assert(agg[1]<=500000000000L && agg[2]<=total*2600000000L*2600000000L);
  assert(abs(agg[4])+agg[5]<=total*300000000L);
 }
 if(d==4){
  cout<<"center "<<agg[4]/total<<" error "<<agg[5]/total+2<<endl;
  assert(agg[3]<=total*38400000000L);
  assert(agg[4]-agg[5]>=total*38975160000000000L);
  assert(agg[4]+agg[5]<=total*38975320000000000L);
  assert(agg[2]<=total*4470000000000L*4470000000000L);
 }
 cout<<"PASS  dimension "<<d<<endl;
}
