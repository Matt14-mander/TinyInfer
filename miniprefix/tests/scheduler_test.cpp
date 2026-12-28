#include "miniprefix/scheduler.h"
#include <cassert>
#include <iostream>
#include <stdexcept>
using namespace miniprefix;
namespace {
void policy_traces(){
    Scheduler scheduler({4,5,3});
    assert(scheduler.admission_count(0,8)==4);
    assert(scheduler.admission_count(3,8)==1);
    assert(scheduler.admission_count(4,8)==0);
    assert(scheduler.admission_count(5,8)==0);
    assert(scheduler.admission_count(1,0)==0);
    auto plan=scheduler.plan({SchedulePhase::Prefill,SchedulePhase::Decode,SchedulePhase::Prefill,SchedulePhase::Decode});
    const std::vector<std::size_t> indices={1,3,0,2};
    const std::vector<std::size_t> counts={1,1,3,0};
    for(std::size_t i=0;i<indices.size();++i){
        assert(plan.order()[i].active_index==indices[i]);
        assert(plan.take_input(plan.order()[i].phase,10)==counts[i]);
    }
    assert(!plan.has_budget());
    auto fresh=scheduler.plan({SchedulePhase::Prefill,SchedulePhase::Prefill});
    assert(fresh.take_input(SchedulePhase::Prefill,1)==1);
    assert(fresh.take_input(SchedulePhase::Prefill,9)==3);
    assert(fresh.has_budget()); // unused budget does not revisit a candidate
    assert(scheduler.plan({}).order().empty());
    bool rejected=false;
    try{fresh.take_input(SchedulePhase::Prefill,0);}catch(const std::invalid_argument&){rejected=true;}
    assert(rejected);
}
void adaptive_budget(){
    using P=SchedulePhase;
    Scheduler s({4,96,64,35000});
    const std::vector<P> mixed{P::Prefill,P::Decode,P::Prefill};
    auto plan=s.plan(mixed);
    assert(plan.take_input(P::Decode,0)==1);
    auto probe=plan;
    // Short restored suffix returns nine of its ten rows to the next prompt.
    assert(probe.take_input(P::Prefill,1)==1 && probe.take_input(P::Prefill,70)==19);
    assert(!probe.has_budget());
    assert(plan.take_input(P::Prefill,70)==10 && plan.take_input(P::Prefill,70)==10);
    const auto decode=s.costs().decode_us(1);
    assert(s.costs().decode_us(0)==0 && s.costs().decode_us(4)>decode);
    s.observe(0,0,200);
    s.observe(1,0,-100);
    s.observe(1,1,1e9);
    assert(s.costs().decode_us(1)==decode && s.costs().prefill_token_us()==1000);
    s.observe(1,0,35000);
    assert(s.costs().decode_us(1)==20000);
    s.observe(1,10,40000);
    assert(s.costs().prefill_token_us()==1250);
    auto next=s.plan(mixed);
    assert(next.take_input(P::Decode,0)==1);
    assert(next.take_input(P::Prefill,20)==6);
    s.observe(0,10,1e25);
    assert(s.costs().prefill_token_us()<2500);
    Scheduler overloaded({4,8,8,1});
    auto floor=overloaded.plan(mixed);
    assert(floor.take_input(P::Decode,0)==1);
    assert(floor.take_input(P::Prefill,8)==1 && floor.take_input(P::Prefill,8)==1);
    assert(!floor.has_budget());
    auto pure=overloaded.plan({P::Prefill,P::Prefill});
    assert(pure.take_input(P::Prefill,8)==4 && pure.take_input(P::Prefill,8)==4);
    Scheduler tight({4,2,8,1});
    for(std::size_t turn=0;turn<3;++turn){
        auto p=tight.plan({P::Decode,P::Prefill,P::Prefill,P::Prefill},turn);
        assert(p.order()[1].active_index==1+turn);
        assert(p.take_input(P::Decode,0)==1 && p.take_input(P::Prefill,8)==1 && !p.has_budget());
        auto d=tight.plan({P::Decode,P::Decode,P::Decode},turn);
        assert(d.order().front().active_index==turn);
    }
}
void legacy_policy_equivalence(){
    // Independent reference: original Engine's two passes and budget arithmetic.
    // Enumerate phase mixtures, including budgets smaller than decoder count.
    for(int size=0;size<=5;++size)for(int mask=0;mask<(1<<size);++mask)
        for(int budget:{1,2,5,12})for(int chunk:{1,3,8}){
            Scheduler scheduler({5,budget,chunk});std::vector<SchedulePhase> phases;
            for(int i=0;i<size;++i)phases.push_back(mask&(1<<i)?SchedulePhase::Decode:SchedulePhase::Prefill);
            std::vector<std::size_t> expected;
            for(int i=0;i<size;++i)if(mask&(1<<i))expected.push_back(i);
            for(int i=0;i<size;++i)if(!(mask&(1<<i)))expected.push_back(i);
            auto plan=scheduler.plan(phases);int remaining=budget;
            assert(plan.order().size()==expected.size());
            for(std::size_t j=0;j<expected.size();++j){
                const auto index=expected[j];const auto work=plan.order()[j];
                assert(work.active_index==index&&work.phase==phases[index]);
                assert(plan.has_budget()==(remaining>0));
                if(!remaining)break;
                const int suffix=int(index)*2+1;
                int count=1;
                if(phases[index]==SchedulePhase::Prefill){count=suffix;if(count>chunk)count=chunk;if(count>remaining)count=remaining;}
                assert(plan.take_input(work.phase,suffix)==std::size_t(count));remaining-=count;
            }
        }
    for(auto config:{SchedulerConfig{0,1,1},SchedulerConfig{1,0,1},SchedulerConfig{1,1,0}}){
        bool rejected=false;try{Scheduler scheduler(config);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
    }
}
}
int main(){adaptive_budget();policy_traces();legacy_policy_equivalence();std::cout<<"scheduler policy traces passed\n";}
