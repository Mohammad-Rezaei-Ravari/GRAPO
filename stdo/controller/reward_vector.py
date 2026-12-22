"""Experimental reward-trend and detached token-curvature controls.
No claim of improved stability. Hook contract is checked at runtime.
"""
import copy
import math
import os
import torch

MODES = {'kl_seq', 'reward_seq', 'kl_token', 'reward_token', 'vector_kl', 'vector_reward'}

def mode():
    value = os.getenv('GRAPO_CONTROL', 'kl_seq')
    if value not in MODES:
        raise ValueError('Unknown GRAPO_CONTROL: ' + value)
    return value

def reward_mode():
    return mode() in {'reward_seq', 'reward_token', 'vector_reward'}

def vector_mode():
    return mode() in {'vector_kl', 'vector_reward'}

def number(key, default):
    x = float(os.getenv(key, str(default)))
    if not math.isfinite(x):
        raise ValueError(key + ' must be finite')
    return x

class RewardTrend:
    def __init__(self, c0, cmin, cmax, alarm_c):
        self.c0, self.cmin, self.cmax = map(float, (c0, cmin, cmax))
        self.alarm_c = float(alarm_c)
        if not 0 < self.cmin <= self.c0 <= self.cmax or not self.cmin <= self.alarm_c <= self.cmax:
            raise ValueError('Need 0<cmin<=c0,alarm_c<=cmax')
        self.fast_alpha = number('GRAPO_REWARD_FAST', .4)
        self.slow_alpha = number('GRAPO_REWARD_SLOW', .05)
        self.tol = number('GRAPO_REWARD_TOL', .03)
        self.full = number('GRAPO_REWARD_FULL', .12)
        self.floor = number('GRAPO_REWARD_SCALE_FLOOR', .1)
        self.slew = number('GRAPO_REWARD_SLEW', .05)
        self.recover = number('GRAPO_REWARD_RECOVERY', .1)
        self.warmup = int(os.getenv('GRAPO_REWARD_WARMUP', '8'))
        if not (0 < self.slow_alpha < self.fast_alpha <= 1 and 0 <= self.tol < self.full and
                self.floor > 0 and 0 < self.slew <= 1 and 0 < self.recover <= 1 and self.warmup >= 0):
            raise ValueError('Invalid reward controller settings')
        self.n, self.last_id = 0, -1
        self.fast = self.slow = None
        self.risk = 0.
        self.anchor = None
        self.c = self.c0

    def observe(self, reward, observation_id):
        r, oid = float(reward), int(observation_id)
        if not math.isfinite(r):
            raise FloatingPointError('Reward is not finite')
        if oid == self.last_id:
            return self.metrics()
        if oid < self.last_id:
            raise ValueError('Reward observation IDs must increase')
        self.last_id, self.n = oid, self.n + 1
        if self.fast is None:
            self.fast = self.slow = r
        else:
            self.fast += self.fast_alpha * (r-self.fast)
            self.slow += self.slow_alpha * (r-self.slow)
        gap = max(0., (self.slow-self.fast) / max(abs(self.slow), self.floor))
        if self.anchor is not None:
            anchored = (self.anchor-self.fast)/max(abs(self.anchor),self.floor)
            if anchored <= self.tol:
                self.anchor = None
            else:
                gap = max(gap,anchored)
        raw = min(1., max(0., (gap-self.tol)/(self.full-self.tol))) if self.n > self.warmup else 0.
        if raw > 0 and self.anchor is None:
            self.anchor = self.slow
        self.risk = max(raw, (1-self.recover)*self.risk)
        target = self.c0 + self.risk*(self.alarm_c-self.c0)
        step = self.slew*(self.cmax-self.cmin)
        self.c = max(self.cmin, min(self.cmax, self.c + max(-step, min(step, target-self.c))))
        return self.metrics()

    def metrics(self):
        return {'reward_ctrl_n': float(self.n), 'reward_ctrl_fast': float(self.fast or 0.),
                'reward_ctrl_slow': float(self.slow or 0.), 'reward_ctrl_risk': self.risk,
                'reward_ctrl_c': self.c}

    def state_dict(self):
        return copy.deepcopy(self.__dict__)

    def load_state_dict(self, state):
        if set(state) != set(self.__dict__):
            raise ValueError('Controller checkpoint schema mismatch')
        for key in ('c0','cmin','cmax','alarm_c','fast_alpha','slow_alpha','tol','full','floor','slew','recover','warmup'):
            if state[key] != self.__dict__[key]:
                raise ValueError('Controller checkpoint configuration mismatch: '+key)
        self.__dict__.update(copy.deepcopy(state))

@torch.no_grad()
@torch.no_grad()
def token_curvature(x, base, config):
    if x.ndim != 2:
        raise ValueError("Vector curvature requires B,T coordinates")

    strength = number("GRAPO_VECTOR_STRENGTH", 0.5)
    scale = number("GRAPO_VECTOR_DELTA_SCALE", 0.5)
    if strength < 0 or scale <= 0:
        raise ValueError("Need vector strength >= 0 and scale > 0")

    flag = os.getenv("GRAPO_SAT_FIELD_UP", "0")
    if flag not in ("0", "1"):
        raise ValueError("GRAPO_SAT_FIELD_UP must be 0 or 1")

    factor = 1.0 + strength * x.detach().abs() / scale

    if flag == "1":
        is_sat = (
            bool(getattr(config, "use_tanh_gate", False))
            and not bool(getattr(config, "use_log_cosh", False))
            and not getattr(config, "surrogate_family", None)
        )
        if not is_sat or mode() != "vector_reward":
            raise ValueError("Field-up is only supported for SAT/vector_reward")
        c = base.detach() * factor
    else:
        c = base.detach() / factor

    return c.clamp(float(config.c_min), float(config.c_max)).detach()

def tensor_surrogate(x, a, c, config):
    a, c = a.detach(), c.detach()
    if getattr(config, 'surrogate_family', ''):
        raise ValueError('Vector experiment supports only SAT/BRC/EQ')
    if number('STDO_ASYM_CAP', 0.) != 0:
        raise ValueError('Disable STDO_ASYM_CAP for vector experiment')
    if bool(getattr(config, 'use_log_cosh', False)):
        s = a.abs() + float(getattr(config, 'stdo_epsilon', .01))
        variant = str(getattr(config, 'log_cosh_mode', 'eq')).lower()
        z = c*x if variant == 'brc' else x
        logcosh = z.abs() + torch.nn.functional.softplus(-2*z.abs()) - math.log(2.)
        if variant == 'brc':
            return a*x - s*logcosh/c
        if variant == 'eq':
            return a*x - s*c*logcosh
        raise ValueError('Expected brc or eq')
    if not bool(getattr(config, 'use_tanh_gate', True)):
        raise ValueError('Vector experiment requires SAT/BRC/EQ')
    return a*torch.tanh(c*x)/c

class _Checkpoint:
    """Accelerate custom-checkpoint object, registered on EVERY rank."""
    def __init__(self, trainer):
        self.trainer = trainer
    def state_dict(self):
        t = self.trainer
        return {'mode': mode(), 'generation_id': t._rv_generation_id,
                'reward': None if t._rv_reward is None else t._rv_reward.state_dict(),
                'u_c': float(t.stdo_config.u_c), 'c_bar': float(t.stdo_config.c_bar),
                'kl_ema': float(getattr(t.stdo_config, 'kl_ema', 0.))}
    def load_state_dict(self, state):
        t = self.trainer
        if state['mode'] != mode():
            raise ValueError('Cannot resume a checkpoint with another control mode')
        t._rv_generation_id = int(state['generation_id'])
        if (state['reward'] is None) != (t._rv_reward is None):
            raise ValueError('Reward controller checkpoint mismatch')
        if t._rv_reward is not None:
            t._rv_reward.load_state_dict(state['reward'])
        for key in ('u_c','c_bar','kl_ema'):
            setattr(t.stdo_config, key, state[key])

def install_runtime(trainer):
    # [reward-vector-explicit-opt-in-v1]
    if "GRAPO_CONTROL" not in os.environ:
        return
    m = mode()
    cfg = trainer.stdo_config
    expected = os.getenv('GRAPO_EXPECT_FAMILY')
    actual = (str(getattr(cfg,'log_cosh_mode','eq')).upper()
              if bool(getattr(cfg,'use_log_cosh',False)) else 'SAT')
    if expected is not None and actual != expected.upper():
        raise ValueError('Expected family '+expected+' but config selects '+actual)
    if not reward_mode() and (not bool(getattr(cfg,'use_adaptive_c',False)) or getattr(cfg,'fixed_c_value',None) is not None):
        raise ValueError('KL comparison arms require adaptive c and no fixed_c_value')
    if str(cfg.method).upper() != 'STDO':
        raise ValueError('GRAPO_CONTROL requires method STDO')
    if int(cfg.num_iterations) != 1:
        raise ValueError('Pilot requires num_iterations=1')
    if bool(getattr(cfg, 'legacy_compat', False)):
        raise ValueError('Pilot requires legacy_compat=False; keep identical across arms')
    if float(getattr(cfg, 'length_norm_power', 1.)) != 1.:
        raise ValueError('Pilot requires length_norm_power=1')
    if bool(getattr(cfg, 'allow_stale_generation_batch', False)):
        raise ValueError('Pilot rejects stale generation batches')
    if int(os.getenv('STDO_MIN_TOKENS','0')) != 0:
        raise ValueError('Disable STDO_MIN_TOKENS in this pilot')
    if os.getenv('STDO_ENT_GATE','0') != '0' or os.getenv('STDO_ENTROPY_CTRL','0') != '0' or bool(getattr(cfg,'use_entropy_ctrl',False)):
        raise ValueError('Disable entropy controllers/gates to isolate reward feedback')
    if number('STDO_ASYM_CAP',0) != 0 or float(getattr(cfg,'outlier_tau',0)) > 0:
        raise ValueError('Disable asymmetry/outlier modifications in this pilot')
    cfg.ratio_level = 'sequence' if m in {'kl_seq','reward_seq'} else 'token'
    trainer._rv_reward, trainer._rv_generation_id = None, 0
    if reward_mode():
        if getattr(cfg, 'fixed_c_value', None) is not None:
            raise ValueError('Remove fixed_c_value in reward-controlled arms')
        if 'GRAPO_REWARD_ALARM_C' not in os.environ:
            raise ValueError('Explicit GRAPO_REWARD_ALARM_C required; direction is an experimental choice')
        trainer._rv_reward = RewardTrend(cfg.c_bar, cfg.c_min, cfg.c_max,
                                        number('GRAPO_REWARD_ALARM_C',cfg.c_bar))
        original_rewards = getattr(trainer, '_calculate_rewards', None)
        if not callable(original_rewards):
            raise RuntimeError('Installed TRL lacks _calculate_rewards. Patch raw reward producer manually; do not use advantages.')
        def capture_rewards(*args, **kwargs):
            out = original_rewards(*args, **kwargs)
            if not isinstance(out, torch.Tensor) or out.ndim != 2:
                raise RuntimeError('Expected TRL _calculate_rewards -> [samples,reward_functions] tensor')
            weights = torch.as_tensor(trainer.reward_weights,device=out.device,dtype=torch.float32).detach()
            if weights.ndim != 1 or out.shape[1] != weights.numel():
                raise RuntimeError('reward_weights shape does not match raw reward columns')
            raw = out.detach().float()
            if torch.isinf(raw).any() or not torch.isfinite(raw).any(dim=1).all():
                raise FloatingPointError('Invalid raw rewards: Inf or all-NaN sample')
            summed = torch.nansum(raw*weights[None,:],dim=1)
            n = torch.tensor(float(summed.numel()),device=raw.device,dtype=torch.float64)
            total = summed.double().sum()
            packed = trainer.accelerator.reduce(torch.stack((total,n)),reduction='sum')
            if packed[1] <= 0:
                raise RuntimeError('No reward observations')
            trainer._rv_captured_rewards.append(float((packed[0]/packed[1]).item()))
            return out
        trainer._calculate_rewards = capture_rewards
        original_generation = trainer._generate_and_score_completions
        def generation(*args, **kwargs):
            trainer._rv_captured_rewards = []
            output = original_generation(*args, **kwargs)
            if trainer.model.training:
                values = trainer._rv_captured_rewards
                if len(values) != 1:
                    raise RuntimeError('Expected exactly one raw reward calculation per generation; got '+str(len(values)))
                trainer._rv_generation_id += 1
                metrics = trainer._rv_reward.observe(values[0],trainer._rv_generation_id)
                cfg.c_bar = trainer._rv_reward.c
                trainer._log_metrics('train',metrics)
            return output
        trainer._generate_and_score_completions = generation
    trainer._rv_checkpoint = _Checkpoint(trainer)
    trainer.accelerator.register_for_checkpointing(trainer._rv_checkpoint)
    wire_hf_sidecar(trainer)


@torch.no_grad()
def token_diagnostics(x, a, c, mask, config):
    w = mask.float()/mask.float().sum(1,keepdim=True).clamp_min(1)
    def mean(z, weight=w):
        return float((z.float()*weight).sum().div(weight.sum().clamp_min(1e-12)).item())
    if bool(getattr(config,'use_log_cosh',False)):
        s = a.abs()+float(getattr(config,'stdo_epsilon',.01))
        brc = str(getattr(config,'log_cosh_mode','eq')).lower() == 'brc'
        z = c*x if brc else x
        g = a-s*torch.tanh(z)*(1 if brc else c)
        response = 1-torch.tanh(z).square()
    else:
        response = 1-torch.tanh(c*x).square()
        g = a*response
    out = {'rv_c_mean':mean(torch.ones_like(x)*c),
           'rv_c_min':float(c.expand_as(x)[mask>0].min()) if (mask>0).any() else float('nan'),
           'rv_c_max':float(c.expand_as(x)[mask>0].max()) if (mask>0).any() else float('nan'),
           'rv_response_mean':mean(response), 'rv_derivative_abs_mean':mean(g.abs())}
    for name, cond in [('pos',a>0),('neg',a<0)]:
        weight = w*cond
        ratio = torch.where(cond, g/torch.where(cond,a,torch.ones_like(a)),torch.zeros_like(g))
        out['stdo_gfac_'+name] = mean(ratio,weight) if weight.sum()>0 else float('nan')
    return out

def wire_hf_sidecar(trainer):
    import inspect
    import json
    from pathlib import Path
    save = getattr(trainer,'_save_checkpoint',None)
    load = getattr(trainer,'_load_optimizer_and_scheduler',None)
    if not callable(save) or not callable(load):
        raise RuntimeError('HF checkpoint hooks unavailable; explicit controller checkpoint adapter required')
    save_sig, load_sig = inspect.signature(save), inspect.signature(load)
    if 'trial' not in save_sig.parameters or 'checkpoint' not in load_sig.parameters:
        raise RuntimeError('Unsupported HF checkpoint signatures')
    def save_checkpoint(*args,**kwargs):
        bound = save_sig.bind(*args,**kwargs)
        trial = bound.arguments.get('trial')
        root = Path(trainer._get_output_dir(trial=trial))/('checkpoint-'+str(trainer.state.global_step))
        result = save(*args,**kwargs)
        if trainer.accelerator.is_main_process:
            root.mkdir(parents=True,exist_ok=True)
            tmp = root/'grapo_control_state.json.tmp'
            tmp.write_text(json.dumps(trainer._rv_checkpoint.state_dict(),allow_nan=False))
            os.replace(tmp,root/'grapo_control_state.json')
        trainer.accelerator.wait_for_everyone()
        return result
    def load_optimizer(*args,**kwargs):
        bound = load_sig.bind(*args,**kwargs)
        checkpoint = bound.arguments.get('checkpoint')
        result = load(*args,**kwargs)
        if checkpoint is not None:
            path = Path(checkpoint)/'grapo_control_state.json'
            if not path.is_file():
                raise RuntimeError('Missing controller state in resume checkpoint: '+str(path)+
                                   '. Fork a new run explicitly instead of silently resetting controller.')
            trainer._rv_checkpoint.load_state_dict(json.loads(path.read_text()))
        return result
    trainer._save_checkpoint = save_checkpoint
    trainer._load_optimizer_and_scheduler = load_optimizer
