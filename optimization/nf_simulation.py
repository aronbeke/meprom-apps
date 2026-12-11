import numpy as np
from copy import deepcopy
import optimization.membrane_transport as mt


def within_percent_tolerance(arr: np.ndarray, ref: np.ndarray, minimum_magnitude: float, epsilon: float) -> bool:
    """
    Checks if all elements of 'arr' are within epsilon percent tolerance of 'ref'.
    Both arrays must have the same shape.

    - For ref[i, j] != 0: relative error <= epsilon%
    - For ref[i, j] == 0: absolute error <= epsilon% of mean(abs(ref))
    """
    if arr.shape != ref.shape:
        raise ValueError("arr and ref must have the same shape.")

    with np.errstate(divide='ignore', invalid='ignore'):
        diff = np.abs(arr - ref)
        mean_magnitude = max(np.mean(np.abs(ref)), minimum_magnitude)
        abs_tol = (epsilon / 100.0) * mean_magnitude

        rel_mask = (ref != 0)
        rel_error_ok = np.all((diff[rel_mask] / np.abs(ref[rel_mask])) <= (epsilon / 100.0))

        abs_mask = ~rel_mask
        abs_error_ok = np.all(diff[abs_mask] <= abs_tol)

    return rel_error_ok and abs_error_ok


class Stage:
    def __init__(self, stage_index, p_feed, pm):
        self.index = stage_index
        self.pm = pm
        self.model = pm['transport_model']
        self.simulation = {
            'Fr': 0.0,
            'cr': [0.0] * pm['ns'],
            'pr': p_feed,
            'Fp': 0.0,
            'cp': [0.0] * pm['ns'],
            'elements': None,
            'p0': p_feed,
            'c0': pm['c_feed'],
            'F0': 0.0,
            'pp': 0.0,
        }

    def feed_mixer(self, F_list, F_dil, c_list):
        """
        Mixes incoming streams based on flowrates and concentrations.
        """
        self.F0 = sum(F_list) + F_dil
        if self.F0 == 0:
            ns = len(c_list[0])
            self.c0 = [0.0] * ns

        weighted_c = np.sum([F * np.array(c) for F, c in zip(F_list, c_list)], axis=0) / self.F0
        self.c0 =  weighted_c.tolist()

    def simulate(self, F_list, c_list, p0, pp, F_dil):
        """
        Simulate a stage with mixed input, model, and membrane parameters.
        """
        self.feed_mixer(F_list, F_dil, c_list)

        ns = self.pm['ns']
        nk = self.pm['nk']
        ne = self.pm['ne']
        A = self.pm['A']
        T = self.pm['T']

        model_fn_map = {
            'sdc': mt.sdc_spiral_wound_mesh_module,
            'sd': mt.sd_spiral_wound_mesh_module,
            'pf': mt.pf_spiral_wound_mesh_module,
        }

        if self.model not in model_fn_map:
            raise ValueError(f"Unrecognized model: {self.model}")

        sim_fn = model_fn_map[self.model]
        solutions = []

        # First element
        args = [self.F0, self.c0, A, T, nk, ns, p0, pp] if self.model == 'sdc' else [self.F0, self.c0, A, T, ns, p0, pp]
        sol = sim_fn(args, self.pm)
        solutions.append(sol)

        # Remaining elements
        for _ in range(ne - 1):
            args = [
                solutions[-1]['Fr'], solutions[-1]['cr'],
                A, T, nk, ns, solutions[-1]['pr'], pp
            ] if self.model == 'sdc' else [
                solutions[-1]['Fr'], solutions[-1]['cr'],
                A, T, ns, solutions[-1]['pr'], pp
            ]
            sol = sim_fn(args, self.pm)
            solutions.append(sol)

        Fp_total = sum(e['Fp'] for e in solutions)
        cp_final = np.sum([e['Fp'] * np.array(e['cp']) for e in solutions], axis=0) / Fp_total

        self.simulation = {
            'Fr': solutions[-1]['Fr'],
            'cr': solutions[-1]['cr'],
            'pr': solutions[-1]['pr'],
            'Fp': Fp_total,
            'cp': cp_final.tolist(),
            'elements': solutions,
            'p0': p0,
            'c0': self.c0,
            'F0': self.F0,
            'pp': pp,
        }


class NFSystem:
    def __init__(self, pm, process_pm):
        self.pm = pm
        self.ns = pm['ns']
        self.model = pm['transport_model']
        self.model_x = pm['model_x']
        self.n_stages = pm['nst']
        self.F_feed = pm['F_feed']
        self.c_feed = pm['c_feed']

        self.p_feed = process_pm['p_feed']
        self.pp_list = process_pm['pp_list']
        self.LambdaNorm_mx = process_pm['LambdaNorm_mx']
        self.PiNorm_mx = process_pm['PiNorm_mx']
        self.dNorm_vector = process_pm['dNorm_vector']
        self.fNorm_vector = process_pm['fNorm_vector']

        self.stages = [Stage(i, self.p_feed, pm) for i in range(self.n_stages)]

    def simulate(self, epsilon=1.0, max_iter=100, warm_start=None):
        '''
        warm_start (optional): dict(Lambda_mx, Pi_mx [recycle flows], cr, cp [per stage]) to start the recycle
        iteration from a known stream table (e.g. an optimizer solution) instead of empty recycles.
        self.nan_events counts the element solutions replaced by 0 (failed transport solves).
        '''
        ns = self.ns
        F_dil_feed = self.pm['F_dil_feed']
        self.nan_events = 0

        self.F_dil_list = [self.dNorm_vector[i] * F_dil_feed for i in range(self.n_stages)]
        F_feed_split = [self.fNorm_vector[i] * self.F_feed for i in range(self.n_stages)]

        counter = 0

        self.Lambda_mx = np.zeros_like(self.LambdaNorm_mx)
        self.Pi_mx = np.zeros_like(self.PiNorm_mx)
        if warm_start is not None:
            self.Lambda_mx = np.array(warm_start['Lambda_mx'], dtype=float)
            self.Pi_mx = np.array(warm_start['Pi_mx'], dtype=float)
            for i in range(self.n_stages):
                self.stages[i].simulation['cr'] = list(warm_start['cr'][i])
                self.stages[i].simulation['cp'] = list(warm_start['cp'][i])

        while True:
            print('Starting iteration',counter)
            self.Lambda_mx_new = np.zeros_like(self.Lambda_mx)
            self.Pi_mx_new = np.zeros_like(self.Pi_mx)

            for i in range(self.n_stages):
                F_inputs, c_inputs = [], []

                F_inputs.append(F_feed_split[i])
                c_inputs.append(self.c_feed)

                for j in range(self.n_stages):
                    if self.Lambda_mx[j, i] > 0:
                        F_inputs.append(self.Lambda_mx[j, i])
                        c_inputs.append(self.stages[j].simulation['cr'])

                for j in range(self.n_stages):
                    if self.Pi_mx[j, i] > 0:
                        F_inputs.append(self.Pi_mx[j, i])
                        c_inputs.append(self.stages[j].simulation['cp'])

                self.stages[i].simulate(
                    F_inputs,
                    c_inputs,
                    self.p_feed,
                    self.pp_list[i],
                    self.F_dil_list[i]
                )

                if np.isnan(self.stages[i].simulation['Fr']):
                    self.stages[i].simulation['Fr'] = 0.0
                    self.nan_events += 1
                if np.isnan(self.stages[i].simulation['Fp']):
                    self.stages[i].simulation['Fp'] = 0.0
                    self.nan_events += 1
                for solute in range(ns):
                    if np.isnan(self.stages[i].simulation['cr'][solute]):
                        self.stages[i].simulation['cr'][solute] = 0.0
                        self.nan_events += 1
                    if np.isnan(self.stages[i].simulation['cp'][solute]):
                        self.stages[i].simulation['cp'][solute] = 0.0
                        self.nan_events += 1

            for i in range(self.n_stages):
                for j in range(self.n_stages):
                    self.Lambda_mx_new[j, i] = self.stages[j].simulation['Fr'] * self.LambdaNorm_mx[j, i]
                    self.Pi_mx_new[j, i] = self.stages[j].simulation['Fp'] * self.PiNorm_mx[j, i]                

            self.F_retentate = sum((self.stages[i].simulation['Fr'] - sum(self.Lambda_mx_new[i,j] for j in range(self.n_stages))) for i in range(self.n_stages))
            self.F_permeate = sum((self.stages[i].simulation['Fp'] - sum(self.Pi_mx_new[i,j] for j in range(self.n_stages))) for i in range(self.n_stages))
            self.c_retentate = np.zeros(ns)
            self.c_permeate = np.zeros(ns)
            for k in range(ns):
                self.c_retentate[k] = sum((self.stages[i].simulation['Fr'] * self.stages[i].simulation['cr'][k] - sum(self.Lambda_mx_new[i,j] * self.stages[i].simulation['cr'][k] for j in range(self.n_stages))) for i in range(self.n_stages)) / self.F_retentate
                self.c_permeate[k] = sum((self.stages[i].simulation['Fp'] * self.stages[i].simulation['cp'][k] - sum(self.Pi_mx_new[i,j] * self.stages[i].simulation['cp'][k] for j in range(self.n_stages))) for i in range(self.n_stages)) / self.F_permeate

            if (
                within_percent_tolerance(self.Lambda_mx_new, self.Lambda_mx, self.F_feed, epsilon)
                and within_percent_tolerance(self.Pi_mx_new, self.Pi_mx, self.F_feed, epsilon) and counter > self.n_stages + 1
            ):
                print('Superstructure converged after {} iterations'.format(counter))
                break

            if counter >= max_iter:
                print('Superstructure did NOT converge after {} iterations'.format(counter))
                raise ValueError("Superstructure did not converge")

            self.Lambda_mx = deepcopy(self.Lambda_mx_new)
            self.Pi_mx = deepcopy(self.Pi_mx_new)
            counter += 1


    def compute_descriptors(self):
        retentate_recovery = []
        permeate_recovery = []
        for i in range(self.ns):
            retentate_recovery.append((self.F_retentate * self.c_retentate[i]) / (self.F_feed * self.c_feed[i]))
            permeate_recovery.append((self.F_permeate * self.c_permeate[i]) / (self.F_feed * self.c_feed[i]))

        retentate_solvent_recovery = self.F_retentate / (self.F_feed + sum(self.F_dil_list[i] for i in range(self.n_stages)))
        permeate_solvent_recovery = self.F_permeate / (self.F_feed + sum(self.F_dil_list[i] for i in range(self.n_stages)))

        dilution_ratio = sum(self.F_dil_list[i] for i in range(self.n_stages)) / (sum(self.F_dil_list[i] for i in range(self.n_stages)) + self.F_feed)

        retentate_separation_factor = np.zeros((self.ns, self.ns))
        permeate_separation_factor = np.zeros((self.ns, self.ns))
        for i in range(self.ns):
            for j in range(self.ns):
                retentate_separation_factor[i, j] = (self.c_retentate[i] / self.c_retentate[j]) / (self.c_feed[i] / self.c_feed[j])
                permeate_separation_factor[i, j] = (self.c_permeate[i] / self.c_permeate[j]) / (self.c_feed[i] / self.c_feed[j])

        if self.model_x:
            p_pump = (self.F_feed * self.p_feed - self.pm['pex_eff'] * self.F_retentate * self.p_feed * (1-dilution_ratio)) / self.F_feed
            if sum(self.F_dil_list[i] for i in range(self.n_stages)) < 1e-5:
                p_dil_pump = self.p_feed
            else:
                p_dil_pump = (sum(self.F_dil_list[i] for i in range(self.n_stages)) * self.p_feed - self.pm['pex_eff'] * self.F_retentate * self.p_feed * dilution_ratio) / sum(self.F_dil_list[i] for i in range(self.n_stages))
        else:
            p_pump = self.p_feed
            p_dil_pump = self.p_feed

        # Dilution power - Psi_d
        Psi_d = np.array([(1 / self.pm['pump_eff']) * self.F_dil_list[i] * p_dil_pump for i in range(self.n_stages)])

        # Retentate recirculation power - Psi_Lambda

        Psi_Lambda = np.zeros_like(self.Lambda_mx)
        Psi_Pi = np.zeros_like(self.Pi_mx)
        for i in range(self.n_stages):
            for j in range(self.n_stages):
                if self.Lambda_mx[i, j] > 0:
                    # Lambda_mx / Pi_mx hold the recycle flows (Fr * LambdaNorm, Fp * PiNorm), not fractions
                    Psi_Lambda[i, j] = (1 / self.pm['pump_eff']) * self.Lambda_mx[i, j] * (self.stages[j].simulation['p0'] - self.stages[i].simulation['pr'])
                if self.Pi_mx[i, j] > 0:
                    Psi_Pi[i, j] = (1 / self.pm['pump_eff']) * self.Pi_mx[i, j] * (self.stages[j].simulation['p0'] - self.stages[i].simulation['pp'])

        total_power = (
            (1 / self.pm['pump_eff']) * self.F_feed * p_pump
            + np.sum(Psi_d)
            + np.sum(Psi_Lambda)
            + np.sum(Psi_Pi)
        )

        retentate_molar_power = np.zeros(self.ns)
        permeate_molar_power = np.zeros(self.ns)
        for i in range(self.ns):
            retentate_molar_power[i] = total_power / retentate_recovery[i]
            permeate_molar_power[i] = total_power / permeate_recovery[i]

        descriptors = {
            "Lambda_mx": self.Lambda_mx,
            "Pi_mx": self.Pi_mx,
            "c_retentate": self.c_retentate,
            "c_permeate": self.c_permeate,
            "retentate_recovery": retentate_recovery,
            "permeate_recovery": permeate_recovery,
            "retentate_solvent_recovery": retentate_solvent_recovery,
            "permeate_solvent_recovery": permeate_solvent_recovery,
            "retentate_separation_factor": retentate_separation_factor,
            "permeate_separation_factor": permeate_separation_factor,
            "p_pump": p_pump,
            "total_power": total_power,
            "retentate_molar_power": retentate_molar_power,
            "permeate_molar_power": permeate_molar_power,
            "Psi_d": Psi_d,
            "Psi_Lambda": Psi_Lambda,
            "Psi_Pi": Psi_Pi,
            "retentate_flow_rate": self.F_retentate,
            "permeate_flow_rate": self.F_permeate,
            "retentate_pressure": self.p_feed,
            "dilution_ratio": dilution_ratio,
            "p_dil_pump": p_dil_pump
        }

        return descriptors, self.stages
