/*
** This is a core of Metropolis Monte Carlo sampling procedure for
** simplified polypeptides. It contains the energy functions and
** the simulation procedure.
**
** Copyright (c) 2004 - 2010 Alexei Podtelezhnikov
** Copyright (c) 2007 - 2013 Nikolas Burkoff, Csilla Varnai and David Wild
*/

/* MC move and metropolis criteria */
#ifndef ADCP_DEVICE
void transmutate(Chain *chain, Chaint *chaint, Biasmap *biasmap, double ampl, double logLstar, double *currE, simulation_params *sim_params);
#endif

#ifndef ADCP_DEVICE
int flipChain(Chain *chain, Chaint *chaint, Biasmap *biasmap, double ampl, double logLstar, double *currE, simulation_params *sim_params);
#endif

#ifndef ADCP_DEVICE
int rotate_cyclic(Chain *chain, Chaint *chaint, Biasmap *biasmap, double ampl, double logLstar, double *currE, simulation_params *sim_params);
#endif

#ifndef ADCP_DEVICE
int transopt(Chain *chain, Chaint *chaint, Biasmap *biasmap, double ampl, double logLstar, double *currE, simulation_params *sim_params, int mod);
#endif

int move(Chain *chain, Chaint *chaint, Biasmap *biasmap, double logLstar, double *currE, int changeamp, simulation_params *sim_params);
void finalize(Chain *chain, Chaint *chaint, Biasmap *biasmap);

#ifdef ADCP_STATS
void adcp_stats_print(void);
/* Device-shared: its body is in energy_device.h, where it is static inline
   under ADCP_DEVICE, so that unit must not see the declaration. */
#ifndef ADCP_DEVICE
static int transmove(Chain *chain, Chaint *chaint, Biasmap *biasmap, double ampl, double logLstar, double *currE, simulation_params *sim_params);
#endif

/* Device-shared: its body is in energy_device.h, where it is static inline
   under ADCP_DEVICE, so that unit must not see the declaration. */
#ifndef ADCP_DEVICE
int indMoved(int ind, int start, int end);
#endif

#endif
