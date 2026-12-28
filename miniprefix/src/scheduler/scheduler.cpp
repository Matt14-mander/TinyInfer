#include "miniprefix/scheduler.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace miniprefix {
namespace {
// Sublinear scaling reflects shared weight reads across Decode rows.
double scale(std::size_t rows){return 1.0+0.15*double(rows-1);}
void update(double& estimate,double sample){
    // Bound the effect of a descheduled step without ignoring repeated load.
    estimate=std::max(1.0,0.75*estimate+0.25*std::clamp(sample,estimate*0.25,estimate*4));
}
}
double ExecutionCostModel::decode_us(std::size_t rows) const{
    return rows ? decode_us_*scale(rows) : 0;
}
void ExecutionCostModel::observe(std::size_t decode,std::size_t prefill,double elapsed_us){
    if(!std::isfinite(elapsed_us)||elapsed_us<=0)return;
    if(!prefill){
        if(decode)update(decode_us_,elapsed_us/scale(decode));
    }else if(!decode || prefill>=8){
        // Small mixed suffixes are dominated by the error in the Decode estimate.
        update(prefill_us_,(elapsed_us-decode_us(decode))/prefill);
    }
}
void Scheduler::observe(std::size_t decode,std::size_t prefill,double elapsed_us){
    if(config_.decode_target_us)costs_.observe(decode,prefill,elapsed_us);
}
Scheduler::Scheduler(SchedulerConfig config):config_(config){
    if(config.max_batch_size<1||config.token_budget<1||config.prefill_chunk<1)
        throw std::invalid_argument("invalid scheduler configuration");
}
std::size_t Scheduler::admission_count(std::size_t active,std::size_t waiting) const{
    const auto capacity=std::size_t(config_.max_batch_size);
    return active>=capacity?0:std::min(waiting,capacity-active);
}
SchedulePlan Scheduler::plan(const std::vector<SchedulePhase>& phases,std::size_t turn) const{
    return SchedulePlan(phases,config_,costs_,turn);
}
SchedulePlan::SchedulePlan(const std::vector<SchedulePhase>& phases,const SchedulerConfig& config,
                           const ExecutionCostModel& costs,std::size_t turn):
    remaining_(config.token_budget),chunk_(config.prefill_chunk),dynamic_(config.decode_target_us!=0){
    for(auto phase:{SchedulePhase::Decode,SchedulePhase::Prefill})
        for(std::size_t i=0;i<phases.size();++i)
            if(phases[i]==phase)order_.push_back({i,phase});
    if(!dynamic_)return;
    const auto decode=std::size_t(std::count(phases.begin(),phases.end(),SchedulePhase::Decode));
    prefills_=phases.size()-decode;
    // Rotate only within a phase when the hard budget cannot serve every row.
    if(remaining_<decode)
        std::rotate(order_.begin(),order_.begin()+turn%decode,order_.begin()+decode);
    if(!prefills_ || remaining_<=decode)return;
    const auto hard=remaining_-decode;
    if(hard<prefills_)
        std::rotate(order_.begin()+decode,order_.begin()+decode+turn%prefills_,order_.end());
    if(!decode)return; // No active generation to protect.
    const double slack=std::max(0.0,config.decode_target_us-costs.decode_us(decode));
    const auto affordable=std::size_t(std::min(double(hard),slack/costs.prefill_token_us()));
    remaining_=decode+std::min(hard,std::max(prefills_,affordable));
}
const std::vector<ScheduledRequest>& SchedulePlan::order() const{return order_;}
bool SchedulePlan::has_budget() const{return remaining_!=0;}
std::size_t SchedulePlan::take_input(SchedulePhase phase,std::size_t unprefilled_tokens){
    if(!remaining_)return 0;
    if(phase==SchedulePhase::Prefill&&!unprefilled_tokens)
        throw std::invalid_argument("prefill requires an uncached suffix");
    auto limit=remaining_;
    if(dynamic_ && phase==SchedulePhase::Prefill && prefills_){
        // Restore first. A short hit leaves its unused share for later rows.
        limit=remaining_/prefills_+std::size_t(remaining_%prefills_!=0);
        --prefills_;
    }
    const auto count=phase==SchedulePhase::Decode?std::size_t(1):
        std::min({unprefilled_tokens,chunk_,limit});
    remaining_-=count;return count;
}
} // namespace miniprefix
