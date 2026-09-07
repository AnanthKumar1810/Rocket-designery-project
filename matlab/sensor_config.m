function cfg = sensor_config()
%SENSOR_CONFIG  13 continuous sensors from the project charter's sensor
%list, ported from sensors_config.py.
%
%*** ALL NUMBERS BELOW ARE PLACEHOLDERS ***
%None of these came from a real engine model, real PT-01 data, or a
%datasheet. They are structurally plausible round numbers for a small
%bi-propellant gas-generator-cycle engine, chosen ONLY so the pipeline has
%something consistent to run end-to-end. Replace every value once your
%propulsion sub-team / real sensor specs are available -- nothing
%downstream needs to change except this file.
%
%Excluded (and why, same reasoning as the Python version):
%   TIME                    - not a sensor
%   THRUST, ALT, VEL, MASS,
%   DRAG                    - not stationary signals; they change by
%                              design over the flight profile. A fixed-
%                              baseline Z-score/EWMA check is not the
%                              right tool for these.
%   VE-01, VE-02             - valve positions are commanded/discrete
%                              states, not continuous noisy signals.
%
%Returns a containers.Map: sensor_id -> struct(name, unit, nominal, noise_std)

    cfg = containers.Map();

    cfg('PT-01') = struct('name','Chamber Pressure',        'unit','bar',  'nominal',20.0,    'noise_std',0.30);
    cfg('PT-02') = struct('name','Fuel Tank Pressure',       'unit','bar',  'nominal',25.0,    'noise_std',0.30);
    cfg('PT-03') = struct('name','LOX Tank Pressure',        'unit','bar',  'nominal',25.0,    'noise_std',0.30);
    cfg('PT-05') = struct('name','Fuel Pump Outlet Pressure','unit','bar',  'nominal',40.0,    'noise_std',0.50);
    cfg('PT-06') = struct('name','LOX Pump Outlet Pressure', 'unit','bar',  'nominal',40.0,    'noise_std',0.50);
    cfg('TC-01') = struct('name','Injector Temperature',     'unit','K',    'nominal',300.0,   'noise_std',4.0);
    cfg('TC-02') = struct('name','Nozzle Temperature',       'unit','K',    'nominal',800.0,   'noise_std',12.0);
    cfg('TC-03') = struct('name','Bearing Temperature',      'unit','K',    'nominal',350.0,   'noise_std',4.0);
    cfg('FR-01') = struct('name','Fuel Flow Rate',           'unit','kg/s', 'nominal',5.0,     'noise_std',0.08);
    cfg('FR-02') = struct('name','LOX Flow Rate',            'unit','kg/s', 'nominal',12.0,    'noise_std',0.15);
    cfg('ST-01') = struct('name','Turbopump Speed',          'unit','rpm',  'nominal',30000.0, 'noise_std',200.0);
    cfg('VIB-01')= struct('name','Turbopump Vibration',      'unit','g',    'nominal',2.0,     'noise_std',0.25);
    cfg('MR-01') = struct('name','Mixture Ratio (O/F)',      'unit','-',    'nominal',2.4,     'noise_std',0.04);
end
